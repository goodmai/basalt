# Bedah Pasca-Pelatihan Ruang Bobot Model Bahasa Besar: Penyuntingan Pengetahuan, Abiliterasi Pakar dan Router, Pelupaan Terkendali, serta Reduksi Struktural Parameter

Pengelolaan ruang parametrik pasca-pelatihan pada model bahasa besar (LLM) hingga Desember 2026 telah membentuk sebuah disiplin komputasional terpadu yang memungkinkan pengubahan terarah terhadap asosiasi faktual, batasan perilaku, dan topologi struktural jaringan saraf tanpa pelatihan ulang penuh. Setiap intervensi lokal atau struktural pada transformer terlatih — penimpaan fakta secara terlokalisasi, penonaktifan mekanisme penolakan (abliterasi), penghapusan selektif jejak sampel pelatihan (pelupaan mesin), atau kompresi parameter (pemangkasan dan reduksi tensor) — bermuara pada komposisi operator atas tensor bobot berbentuk $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, di mana perturbasi aditif $\Delta$, operator proyeksi $\Pi$, masker jarang $M_{\text{prune}}$, dan operator kuantisasi $\mathcal{Q}$ bekerja dalam ruang aktivasi bersama pada aliran residu. Monograf ini mensistematisasi perangkat matematis, mekanisme algoritmik, dan batas-batas empiris dari keempat arah tersebut untuk transformer padat dan arsitektur jarang campuran pakar (Mixture-of-Experts, MoE) berdasarkan publikasi tertelaah sejawat dan pracetak dalam enam bahasa resmi PBB — Inggris, Rusia, Mandarin, Prancis, Spanyol, dan Arab — serta dalam bahasa Jepang dan Portugis.

Sintesis menyeluruh atas hasil-hasil empiris mengungkap tiga keteraturan fundamental dalam bedah bobot pasca-pelatihan. Pertama, penulisan ulang parameter secara lokal tanpa invarian geometris yang ketat merusak konsistensi representasi internal pada penskalaan aliran berurutan: metode penyuntingan generasi pertama (ROME, MEMIT) pada pemasukan fakta tunggal secara sekuensial mengalami transisi fase dari degradasi bertahap menuju keruntuhan katastropik setelah 100–4000 suntingan akibat akumulasi pergeseran $L_2$ pada lapisan-lapisan yang dimodifikasi. Proyeksi ortogonal perturbasi ke dalam ruang nol kiri dari kunci-kunci yang dipertahankan (AlphaEdit, MoEEdit) menekan interferensi orde pertama hingga skala 2000 suntingan berurutan, namun kehilangan jaminan matematis pada arsitektur dengan pasca-normalisasi cabang nonlinier (seperti `post_feedforward_layernorm` pada Gemma-2) dan menunjukkan transfer lintas-bahasa yang lemah antarbahasa yang berjauhan secara tipologis akibat anisotropi representasi tersembunyi. Kedua, pada model MoE jarang, perutean dinamis menciptakan "jalan pintas optimasi" (alignment/unlearning shortcut): baik pada penyelarasan keamanan maupun pelupaan mesin, pembaruan gradien menata ulang bobot router alih-alih memodifikasi pakar itu sendiri, sehingga pengetahuan berbahaya atau privat tetap utuh di dalam pakar yang tidak aktif dan rentan terhadap perutean paksa (Expert Forcing) serta penyamaran terarah pada neuron penolakan (GateBreaker, di mana penetapan nilai nol pada kurang dari 2.9% neuron meningkatkan tingkat keberhasilan rata-rata serangan pada delapan model MoE dari 7.4% menjadi 64.9%). Ketiga, operator modifikasi dan reduksi parameter bersifat tidak komutatif: pelupaan aproksimatif dengan langkah pembelajaran kecil berkonvergensi ke minimum fungsi kerugian yang sempit dan berkelengkungan tinggi, sehingga kuantisasi 4-bit berikutnya memulihkan rata-rata hingga 83% pengetahuan yang "telah dihapus" akibat pembulatan pergeseran bobot yang kecil kembali ke sel kuantisasi asalnya, sementara masker nol pemangkasan membentuk saluran samping bagi pemulihan matriks berperingkat rendah atas konsep-konsep yang terhapus.

Monograf ini terbagi menjadi inti teoretis-mekanistis (Bab 1–5), yang memuat penurunan persamaan, analisis kompleksitas komputasional, dan pembahasan kondisi batas masing-masing mekanisme, serta empat bagian terapan (Lampiran A–D) yang menyajikan grafik empiris multipanel (Lampiran A), diagram arsitektural dan geometris (Lampiran B), implementasi perangkat lunak algoritma dalam Python/PyTorch (Lampiran C), serta ikhtisar terminologis dan ilmiah multibahasa lintas delapan tradisi bahasa (Lampiran D).
## Bab 1. Penyuntingan Bobot Lokal dan Global: dari Memori Asosiatif Peringkat-Satu hingga Proyeksi Ruang Nol dan Pembaruan Tensor MoE

### 1.1. Penelusuran Kausal dan FFN sebagai Memori Asosiatif Linear: Formalisme ROME, MEMIT, dan PMET

Paradigma «lokalisasi, lalu sunting» (locate-then-edit) bertumpu pada interpretasi perseptron dua lapis (FFN / MLP) dari transformer autoregresif sebagai memori asosiatif linear bertipe «kunci — nilai». Pada dekoder standar, keadaan tersembunyi token $t$ pada lapisan $l$ diperbarui di sepanjang aliran residual aditif (residual stream):

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ atau, dalam arsitektur SwiGLU modern, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, di mana $\gamma(\cdot)$ menyatakan normalisasi lapisan, vektor pasca-aktivasi nonlinear $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ berperan sebagai «kunci» informasi, sedangkan matriks keluaran $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ memetakannya ke vektor «nilai» $m_t^{(l)}$.

Untuk mengidentifikasi simpul-simpul yang memediasi pengambilan triplet faktual $(s, r, o)$ (subjek $s$, relasi $r$, objek $o$), Meng dkk. memperkenalkan prosedur penelusuran kausal (causal tracing) berbasis analisis mediasi. Jaringan dijalankan dalam tiga keadaan: eksekusi «bersih» menghasilkan probabilitas dasar objek target $P[o]$; eksekusi «berderau» dengan penambahan derau Gaussian $\epsilon \sim \mathcal{N}(0, \nu)$ pada embedding masukan token subjek $h_i^{(0)}$ menurunkan probabilitas menjadi $P^*[o]$, sehingga mendefinisikan efek total $\text{TE} = P[o] - P^*[o]$; eksekusi ketiga, yaitu eksekusi «terpulihkan», mengembalikan nilai bersih pada satu keadaan tersembunyi $h_i^{(l)}$ sembari mempertahankan masukan berderau, untuk mengukur efek kausal tidak langsung (Indirect Effect, IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Perataan nilai IE pada sampel fakta mengungkap konsentrasi kontribusi kausal yang tinggi di MLP lapisan menengah pada posisi token terakhir dari nama subjek $S$. Berdasarkan pengamatan ini, metode Rank-One Model Editing (ROME) merumuskan penyisipan pasangan baru $(k^*, v^*)$ di atas matriks $W$ yang sudah menyimpan $n$ pasangan $(K, V)$ dalam arti galat kuadrat minimum $\min_W \|WK - V\|_F^2$ (yang memenuhi persamaan normal $W K K^\top = V K^\top$) sebagai masalah optimisasi terkendala dengan kendala kesamaan linear $\hat{W} k^* = v^*$. Fungsi Lagrange dengan vektor pengali $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ ditulis dalam bentuk:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Menyamakan turunan parsial terhadap $\hat{W}$ dengan nol menghasilkan $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. Pengurangan identitas tak terganggu $W K K^\top = V K^\top$ dan penandaan kovariansi tak terpusat kunci yang simetris dan tak singular dengan $C = K K^\top$ (yang diestimasi secara empiris sebagai $\lambda \mathbb{E}_k[k k^\top]$ pada sampel teks umum) menghasilkan pembaruan analitik peringkat-1:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ Kunci $k^*$ dihitung dengan merata-ratakan aktivasi pada sekumpulan prefiks teks acak untuk invariansi terhadap konteks, sedangkan vektor target $v^*$ ditemukan melalui optimisasi gradien atas rugi entropi silang dalam memprediksi objek baru $o^*$ dengan regularisasi divergensi KL untuk mempertahankan sifat esensial subjek $s$. Namun demikian, penelitian lanjutan tentang interpretabilitas mekanistik (Hase dkk., NeurIPS 2023) mengungkap nuansa metodologis yang penting: besaran efek kausal IE suatu lapisan tertentu berkorelasi lemah dengan keberhasilan penyuntingan bobot pada lapisan tersebut — pemilihan lapisan penyuntingan memang krusial bagi keterpecahan linear dari injeksi ke dalam aliran residual, tetapi pengetahuan faktual itu sendiri tersebar di seluruh jaringan lebih luas daripada simpul yang terlokalisasi.

Karena koreksi satu lapisan berperingkat 1 membebani norma dari satu matriks tunggal saat menulis ribuan fakta secara bersamaan, algoritma Mass-Editing Memory in a Transformer (MEMIT) mendistribusikan pembaruan ke seluruh rangkaian lapisan kritis $\mathcal{R} = \{l_1, \dots, l_L\}$ untuk satu batch yang terdiri dari $u$ asosiasi baru $(K_1, M_1)$. Minimisasi total galat $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ terhadap pertambahan $\Delta = \hat{W} - W_0$ direduksi menjadi persamaan normal blok $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, yang dengan mempertimbangkan $W_0 K_0 K_0^\top = M_0 K_0^\top$ menghasilkan rumus bentuk tertutup untuk setiap lapisan $l \in \mathcal{R}$:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ Vektor pergeseran target aliran residual $\delta_i = z_i - h_i^{(L)}$, yang ditemukan melalui optimisasi pada lapisan kritis teratas $L$, didistribusikan ke seluruh lapisan sebagai $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ dengan penghitungan ulang kunci masukan $K_l$ secara berurutan dari bawah ke atas seiring dimodifikasinya matriks di lapisan bawah. Dalam pengujian batch serentak terhadap 10.000 suntingan zsRE pada model GPT-J (6B), MEMIT mencapai skor integral 50.7 (efikasi 96.7%, generalisasi pada parafrasa 89.7%, spesifisitas 26.6%), sedangkan ROME terdegradasi hingga skor 2.6 dengan spesifisitas anjlok menjadi 0.9% (lihat panel tengah pada Lampiran A.1).

Penyempurnaan arsitektural dari skema ini diajukan dalam metode Precise Model Editing in a Transformer (PMET, Li dkk.). Pada MEMIT, seluruh pergeseran target dari keadaan tersembunyi blok transformer ditulis ke dalam bobot FFN, terlepas dari kontribusi paralel mekanisme multi-head self-attention (MHSA) yang berfungsi sebagai mekanisme ekstraksi kontekstual. PMET secara bersama-sama mengoptimalkan keadaan tersembunyi komponen transformer dan MHSA, tetapi memperbarui bobot FFN secara eksklusif berdasarkan komponen targetnya sendiri, menggantikan pembagian residu yang seragam dengan distribusi berdasarkan hukum akar kuadrat di sepanjang lapisan kritis. Menurut analisis tinjauan penelitian aslinya, pada 10.000 suntingan kontrafaktual CounterFact di GPT-J (6B), PMET meningkatkan efikasi hingga 99.5% dan generalisasi hingga 92.8% (dibandingkan 98.9% dan 88.6% pada MEMIT dengan sedikit penurunan spesifisitas), serta pada model GPT-NeoX (20B) meningkatkan generalisasi dari 82.2% menjadi 89.4%. Pada cabang terkait dari penyuntingan hemat-parameter yang tercermin dalam jurnal akademik Tiongkok, metode RoseLoRA memperkenalkan pembaruan jarang selektif di dalam matriks adaptasi berperingkat rendah, sehingga mencegah peleburan suntingan titik ke seluruh parameter lapisan pralatih.

### 1.2. Aritmetika Tugas Global dan Meta-Penyunting Gradien: Task Arithmetic dan MEND

Berbeda dengan penulisan ulang triplet fakta individual, penyuntingan global atas keterampilan perilaku dan domain di ruang bobot diwujudkan melalui aritmetika vektor tugas (Task Arithmetic, Ilharco dkk., ICLR 2023). Untuk model pralatih $\theta^{\text{pre}} \in \mathbb{R}^P$ dan model $\theta_t^{\text{ft}}$ yang disempurnakan pada tugas $t$, vektor tugas didefinisikan sebagai pergeseran berarah $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Operasi linear terhadap vektor-vektor ini memungkinkan pembentukan checkpoint multi-tugas ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), pemindahan kompetensi dalam mode zero-shot melalui analogi vektor, serta penekanan selektif atas keterampilan yang tidak diinginkan dengan membalik tanda ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). Dalam eksperimen para penulis, pengurangan vektor toksisitas menurunkan proporsi generasi toksik pada model GPT-2 sebesar 6 kali lipat (dari 4.8% menjadi 0.8%) sembari mempertahankan kelancaran bahasa, sementara negasi vektor tugas spesifik pada model CLIP menurunkan akurasi pada tugas target rata-rata sebesar 45.8 poin persentase dengan kehilangan akurasi hanya 1–2% pada himpunan kontrol ImageNet, di mana selektivitas penyuntingan meningkat secara monoton seiring bertambahnya skala model.

Syarat fundamental bagi kebenaran penjumlahan linear bobot pada jaringan saraf nonlinear diungkap oleh Ortiz-Jimenez dkk. (NeurIPS 2023) melalui formalisme kernel tangen neural (Neural Tangent Kernel, NTK). Aritmetika tugas bekerja tanpa interferensi destruktif ketika sifat keteruraian bobot (weight disentanglement) terpenuhi: arah $\tau_t$ yang berbeda di ruang parameter mengubah keluaran jaringan pada wilayah ruang fungsional yang terpisah secara spasial, yang bersesuaian dengan dukungan masing-masing tugas. Linearisasi eksplisit model di ruang tangen sekitar $\theta^{\text{pre}}$ selama penyempurnaan memperkuat lokalisasi spasial fungsi eigen NTK dan secara signifikan menekan saling penghancuran keterampilan saat menggabungkan sejumlah besar vektor tugas.

Di antara langkah gradien global dan solusi kuadrat terkecil analitik terdapat dekomposisi gradien berbasis hiperjaringan MEND (Model Editor Networks with Gradient Decomposition, Mitchell dkk., ICLR 2022). Pelatihan langsung meta-jaringan yang memetakan matriks gradien $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ menjadi pembaruan terkoreksi dengan ukuran yang sama akan memerlukan kapasitas memori kuadratik terhadap jumlah bobot. MEND memanfaatkan identitas faktorisasi peringkat-1 untuk gradien lapisan linear pada satu contoh:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ di mana $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ adalah vektor masukan lapisan, sedangkan $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ adalah gradien balik terhadap keluaran lapisan. Penggabungan $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ mereduksi dimensi masukan hiperjaringan $g_\ell$ dari $d^2$ menjadi $2d$. Jaringan $g_\ell$ itu sendiri diparameterisasi sebagai perseptron dua lapis yang ringkas dengan matriks berperingkat rendah, koneksi residual, serta vektor skala $s_\ell$ dan geseran $o_\ell$ per lapisan (berdasarkan prinsip lapisan FiLM), yang memungkinkan pembagian hanya dua himpunan parameter penyunting di antara seluruh lapisan transformer. Dengan dilatih pada meta-sampel untuk meminimalkan kombinasi rugi entropi silang penyuntingan dan divergensi KL lokalitas pada masukan acak $x_{\text{loc}}$ tanpa menghitung Hessian model dasar, MEND mentransformasikan gradien mentah menjadi pembaruan peringkat-1 yang terlokalisasi $\tilde{\nabla}_{W_\ell}$ dalam satu lintasan.

### 1.3. Kolaps Dua Fase pada Penyuntingan Streaming dan Proyeksi ke Ruang Nol Kiri (AlphaEdit)

Kerentanan serius dari metode generasi pertama muncul saat beralih dari pengujian tunggal ke penyuntingan berurutan secara streaming (sequential editing), ketika model mengalami rangkaian pembaruan $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao, dan Anumanchipalli (ACL 2024 Findings) secara empiris menunjukkan pada model dasar GPT2-XL (1.5B) dan GPT-J (6B) dengan pemasukan fakta CounterFact secara berurutan satu per langkah bahwa ROME dan MEMIT melewati dua fase kerusakan: fase pelupaan bertahap atas suntingan yang telah dimasukkan sebelumnya dan penurunan akurasi pada tugas umum (SST2, MRPC, CoLA, NLI), yang kemudian diikuti oleh titik belok — pelupaan katastrofik yang tajam yang menolkan metrik $F_1$ pada seluruh pengujian terapan. Dalam skenario ini, MEND kehilangan fungsionalitasnya ($F_1 \to 0$) dalam kurang dari 100 suntingan; ROME runtuh pada rentang antara 100 hingga 1.000 suntingan bergantung pada urutan contoh; MEMIT (yang diuji dalam mode berurutan satu per satu yang sama) mempertahankan stabilitas lebih lama berkat distribusi beban antar-lapisan, namun tak terelakkan mengalami kolaps sebelum 1.500 suntingan pada GPT-J dan sekitar 4.000 suntingan pada GPT2-XL.

Sumber fisik dari degradasi ini adalah pertumbuhan monoton jarak $L_2$ yang dinormalisasi terhadap jumlah neuron antara lapisan yang dimodifikasi dan bobot aslinya, yang menyebabkan keluaran lapisan tidak lagi selaras dengan bagian transformer lainnya yang dibekukan. Pada ROME satu lapisan, ancaman khusus datang dari «suntingan pelumpuh» (disabling edits) — fakta-fakta tunggal yang memicu lonjakan norma $L_2$ bobot langsung sebesar tiga orde besaran lebih tinggi daripada suntingan biasa dan seketika membuat model tidak berfungsi. Selain itu, para penulis mencatat defisit transfer templat pada dataset zsRE: setelah fakta disunting dalam format tanya-jawab, model dalam sekitar 70% kasus tidak mampu mereproduksi jawaban yang benar ketika ditanyakan dalam bentuk pelanjutan frasa alami.

Untuk menghilangkan konflik antara penulisan asosiasi baru dan pelestarian asosiasi lama secara matematis, Fang dkk. mengajukan metode AlphaEdit (ICLR 2025 Outstanding Paper), yang menggantikan penalti lunak terhadap $K_0$ dalam fungsi objektif MEMIT dengan proyeksi keras atas perturbasi ke dalam ruang nol kiri dari matriks kunci yang dipertahankan $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Karena matriks kovariansi tak terpusat $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ memiliki ruang nol kiri yang persis sama dengan $K_0$, sementara dimensinya $d_0$ hanya ditentukan oleh ukuran tersembunyi lapisan (beberapa ribu) dan tidak bergantung pada volume korpus, maka dilakukan dekomposisi nilai singular:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ di mana submatriks $\hat{U}$ dibentuk dari vektor eigen yang bersesuaian dengan nilai eigen nol dan nilai eigen kecil ($\le 10^{-2}$). Matriks proyektor $P = \hat{U} \hat{U}^\top$ bersifat simetris ($P = P^\top$), idempoten ($P^2 = P$), dan memenuhi syarat $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Oleh karena itu, dalam kerangka lapisan linear, penambahan perturbasi terproyeksi $\Delta' = \tilde{\Delta} P$ mempertahankan asosiasi terdahulu tetap invarian: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Dengan menghilangkan suku berlebih yang memuat $K_0$ serta menahan matriks kunci dari suntingan yang telah dilakukan sebelumnya $K_p$ dalam mode streaming, AlphaEdit meminimalkan fungsional:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Menyamakan turunan $\frac{\partial J}{\partial \tilde{\Delta}}$ dengan nol menghasilkan solusi bentuk tertutup (implementasi program diberikan pada Listing C.1), yang disisipkan dengan satu baris kode ke dalam alur locate-then-edit dan meningkatkan efikasi rata-ratanya sebesar 36.7%:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Pada rangkaian 2.000 suntingan berurutan (20 batch berisi masing-masing 100 fakta) pada model LLaMA-3-8B di tolok ukur CounterFact, metode AlphaEdit mencapai efikasi 98.90–99.25%, generalisasi 93.40–94.22%, dan spesifisitas 67.88–68.96% sembari mempertahankan kelancaran generasi (Fluency 569.48–622.49), sedangkan ROME dan MEMIT dalam mode streaming serupa kehilangan koherensi teks.

Meskipun demikian, penelitian tentang reproduktifitas, topologi graf, dan multibahasa tahun 2025–2026 menguraikan tiga keterbatasan mendasar dari penyunting berbasis proyeksi. Keterbatasan pertama berkaitan dengan kapasitas ruang nol yang terbatas pada rangkaian sangat panjang: berdasarkan data audit replikasi pada LLaMA-3-8B, ketika jumlah kumulatif suntingan CounterFact meningkat dari 2.000 menjadi 5.000, efikasi AlphaEdit turun dari 99.25% menjadi 49.02%, spesifisitas turun dari 68.96% menjadi 49.49%, dan kelancaran turun dari 569.48 menjadi 324.20 (dengan pemulihan parsial metrik menjelang 10.000 suntingan), yang mencerminkan kejenuhan peringkat matriks terakumulasi $K_p K_p^\top P$ di dalam subruang bebas (lihat panel atas Lampiran A.1). Keterbatasan kedua bersifat arsitektural murni: pada model keluarga Gemma-2, keluaran perseptron sebelum dijumlahkan dengan aliran residual melewati renormalisasi nonlinear `post_feedforward_layernorm` (RMSNorm), sehingga pembaruan keadaan berbentuk $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Karena RMSNorm membagi seluruh vektor keluaran MLP dengan norma Euklideannya, penambahan perturbasi $\Delta W k$ yang ortogonal terhadap $K_0$ *sebelum* normalisasi mengubah penyebut normalisasi dan menimbulkan perturbasi nonlinear tak nol $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ di seluruh aliran residual; akibatnya, efikasi AlphaEdit pada Gemma-2 hanya mencapai 45.25% pada CounterFact, sedangkan akurasi penulisan ulang pada ZsRE turun hingga 0.43%.

Keterbatasan ketiga menyangkut efek samping struktural dalam graf pengetahuan dan anisotropi lintas bahasa. Peneliti Jepang Yuzawa, Ishigaki, dan Maeda (Tokyo Denki University, konferensi JSAI 2026) dalam eksperimen terkontrol pada model bahasa kecil (SLM) mengkaji ketergantungan «efek riak» (Ripple Effect / 波及効果 — pergeseran logit yang tidak disengaja pada fakta non-target yang terkait) terhadap topologi graf pengetahuan dan menunjukkan bahwa meskipun pada graf acak dan graf komunitas-modular sebaran distorsi sampingan kecil dan stabil, graf dengan simpul hub dan lintasan pendek memperlihatkan varians tinggi serta lonjakan distorsi tajam bergantung pada titik penyuntingan (secara paralel, kelompok Kataoka dan Watanabe dari NAIST pada konferensi NLP2026 memperkenalkan protokol *Tighter Locality* untuk evaluasi pelanggaran lokalitas yang lebih ketat). Pada ranah multibahasa, Mousi, Durrani, dan Dalvi (QCRI, Doha, konferensi ArabicNLP 2025) menemukan pada versi bahasa Arab, Jerman, dan Inggris dari ZsRE dan CounterFact adanya isolasi bahasa yang kuat pada suntingan parametrik di LLaMA-2-7B-Chat: apabila suntingan ROME dalam bahasa Inggris memberikan reliabilitas 97.00% saat diuji dalam bahasa Inggris (95.42% pada MEMIT), ketika fakta yang sama ditanyakan dalam bahasa Arab reliabilitasnya hanya 31.85% pada ROME dan 31.92% pada MEMIT, sedangkan transfer balik dari bahasa Arab ke bahasa Inggris masing-masing hanya mencapai 38.06% dan 38.23% (dibandingkan 72.69% pada metode instruktif LTE-EN serta sinkronisasi lintas bahasa terbaik pada pelatihan gabungan Arab-Inggris LTE-AR-EN).
### 1.4. Pengeditan Bobot pada Model Campuran Pakar Jarang: MoEEdit dan MoTE

Penerapan metode pengeditan pada arsitektur campuran pakar (MoE) jarang, di mana blok FFN padat digantikan oleh kumpulan $N$ (atau $E$) pakar $\{W_n\}_{n=1}^N$ dan sebuah perute yang mengaktifkan Top-$K$ pakar per token, menimbulkan dua masalah spesifik: pengikatan aljabar antar-pakar oleh bobot gerbang dan pergeseran distribusi perutean berjenjang (routing distribution shift). Keluaran lapisan MoE merupakan campuran dinamis dari memori asosiatif $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, dengan bobot perute dihitung sebagai $g_\ell = \text{softmax}(s_\ell)$ dari logit $s_\ell = E_\ell^\top u_\ell$. Modifikasi bobot pakar pada lapisan $\ell - 1$ mengganggu representasi masukan lapisan berikutnya sebesar $\delta u_\ell$ dan menggeser logit perute sebesar $\delta s_\ell = E_\ell^\top \delta u_\ell$, mengalihkan token ke Top-$K$ pakar lain pada lapisan-lapisan berikutnya dan merusak stabilitas generasi. Selain itu, minimisasi langsung fungsional terikat pada seluruh $N$ pakar:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$memerlukan inversi sistem global berukuran $(N d_k) \times (N d_k)$, yang dengan jumlah pakar $N$ antara 8 hingga 128 dan dimensi kunci $d_k$ sekitar beberapa ribu menghasilkan kompleksitas komputasi $O(d_m (N d_k)^3)$ dalam waktu dan $O(d_m (N d_k)^2)$ dalam memori.

Kerangka kerja MoEEdit (Gu dkk., 2026) mengatasi kedua kendala tersebut dengan mereparameterisasi pembaruan setiap pakar melalui proyektor individual ke ruang nol dari kunci-kunci yang dipertahankannya $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), yang menekan gangguan pada masukan perute berikutnya ($\delta g_\ell \approx 0$), serta menyelesaikan masalah tereduksi dengan kunci terproyeksi $\tilde{k}_{i,n} = P_n k_{i,n}$ menggunakan metode penurunan koordinat blok (Block Coordinate Descent, BCD). Optimisasi bergantian terhadap satu pakar sementara pakar lainnya dipertahankan tetap mereduksi inversi global menjadi serangkaian sistem ridge kecil yang terkondisi baik berukuran $d_k \times d_k$.

Alternatif bentuk tertutup non-iteratif diusulkan oleh peneliti Rusia Maksimov, Aletov, Bylinkin, Medyakov, Solodkin, dan Beznosikov (Institut Penelitian Independen AI Moskow, BRAIn Lab, dan Universitas Innopolis, 2026) dalam algoritma MoTE (Tensor-Structured Updates for MoE). Para penulis menunjukkan bahwa penerapan langsung identitas matriks Woodbury $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (yang mereduksi inversi dari dimensi $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ ke ukuran batch pengeditan $T \times T$) yang dikombinasikan dengan distribusi berlapis-lapis MEMIT menghasilkan kualitas pengeditan yang rendah pada model MoE karena hilangnya keterkaitan struktural antar-pakar. MoTE menggabungkan matriks `down_proj` dari seluruh pakar pada lapisan tersebut ke dalam tensor orde ketiga $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ dan membatasi gangguan $\Delta \mathcal{W}$ pada manifold Tucker:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$Matriks faktor $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$, dan $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ diekstraksi saat inisialisasi melalui SVD orde tinggi (HOSVD) dengan pemutihan multilinear opsional, sementara secara analitik melalui inversi Woodbury berukuran $T \times T$ hanya dicari inti kecil $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ pada kunci terproyeksi-nol yang terkompresi $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (lihat Listing V.1). Melalui pengumpulan aktivasi dan solusi bentuk tertutup satu kali hanya pada lapisan target, MoTE mempercepat pengeditan model MoE (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) hingga 6 kali lipat dibandingkan metode baseline iteratif sambil mempertahankan stabilitas perutean.

| Metode pengeditan | Arsitektur target | Mekanisme matematis pembaruan | Asimtotika langkah solusi | Skalabilitas dan keterbatasan yang teridentifikasi |
| --- | --- | --- | --- | --- |
| **MEND** | Transformer padat | Transformasi hiperjaringan dari gradien terfaktorisasi peringkat-1 ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ umpan maju hiperjaringan | Kolaps ($F_1 \to 0$) dalam kurang dari 100 pengeditan berurutan; memerlukan pra-pelatihan meta |
| **Task Arithmetic (+ NTK)** | Model padat dari berbagai modalitas | Aljabar linear vektor tugas global $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ penjumlahan per elemen | Memerlukan satu checkpoint dasar yang sama dan keteruraian bobot pada ruang singgung |
| **ROME** | LLM autoregresif padat | Optimisasi Lagrangian bersyarat peringkat-1 pada satu lapisan MLP kritis | $O(d_{\text{ff}}^2)$ dengan $C^{-1}$ terprakomputasi | "Pengeditan penonaktif" menghasilkan lonjakan norma sebesar 3 orde besaran; kolaps streaming dalam 100–1000 pengeditan |
| **MEMIT / PMET** | LLM padat | Pembaruan kuadrat terkecil batch pada lapisan $\mathcal{R}$ (pada PMET — dengan pemisahan MHSA dan akar residu) | $O(d_{\text{ff}}^3)$ per lapisan | Secara batch menampung 10.000 fakta, tetapi pada masukan streaming satu per satu kolaps dalam 1500–4000 pengeditan; transfer lintas bahasa EN↔AR ~32% |
| **AlphaEdit** | LLM padat dengan masukan linear MLP ke aliran | Proyeksi gangguan ke ruang nol kiri $P = \hat{U}\hat{U}^\top$ dari kunci yang dipertahankan $K_0$ | $O(d_{\text{ff}}^3)$ (SVD kovariansi satu kali) | Stabil pada 2000 pengeditan streaming; menurun menjelang 5000 pengeditan dan terganggu pada `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Transformer MoE jarang | Proyeksi nol per pakar $P_n K_n = 0$ + penurunan koordinat blok (BCD) | Serangkaian sistem iteratif $O(d_k^3)$ | Menekan pergeseran perute $\delta g_\ell \approx 0$, tetapi memerlukan beberapa lintasan BCD di seluruh kumpulan pakar |
| **MoTE** | Transformer MoE jarang | Pembatasan pada manifold Tucker orde ke-3 + reduksi Woodbury | $O(T^3)$ per batch berukuran $T$ | Percepatan hingga 6× dibandingkan metode iteratif dengan pengumpulan aktivasi satu kali |
## Bab 2. Abliterasi Pakar dan Router: Penghapusan Konsep Mekanistik dan Pengendalian Jalur Keamanan

### 2.1. Geometri Penolakan pada Aliran Residual dan Penghapusan Konsep Linier Tertutup (Ortogonalisasi Penulisan dan LEACE)

Istilah «abliterasi» (*abliteration* — dari *ablation* dan *obliteration*) merujuk pada modifikasi terarah tanpa pelatihan terhadap matriks bobot LLM yang secara statis menghapus subruang linier dari aliran residual yang memediasi perilaku penolakan terhadap instruksi sensitif. Dalam karya Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, dan Nanda (NeurIPS 2024) pada 13 model dialog terbuka berskala hingga 72 miliar parameter, ditemukan secara empiris bahwa respons penolakan yang terbentuk selama penyelarasan SFT/RLHF sebagian besar dikendalikan oleh subruang aktivasi linier berdimensi satu.

Untuk mengisolasi arah ini, dua himpunan data pelatihan kontras dikumpulkan: kueri berbahaya $D_{\text{harmful}}^{(\text{train})}$ dan kueri aman $D_{\text{harmless}}^{(\text{train})}$. Pada setiap lapisan $l \in [L]$ dan setiap posisi token pasca-instruksi $i \in \mathcal{I}$, vektor rata-rata aliran residual dihitung dan dibentuk keluarga vektor selisih rata-rata (*difference-in-means*, DiM):

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$Dari $|\mathcal{I}| \times L$ vektor kandidat pada himpunan validasi tersisih, dipilih vektor optimal $r = r_{i^*}^{(l^*)}$ (dinormalisasi ke panjang satuan $\hat{r} = \frac{r}{\|r\|_2}$) yang meminimalkan rasio penolakan (`bypass_score`) saat ablasi terarah dengan memenuhi tiga kondisi pembatas: kemampuan vektor untuk menginduksi penolakan pada kueri aman melalui injeksi aditif $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), distorsi kecil pada distribusi probabilitas untuk instruksi aman (`kl_score < 0.1`), dan batas kedalaman lapisan $l^* < 0.8L$ yang mengecualikan penekanan trivial terhadap token leksikal penolakan tepat sebelum pengklasifikasi kosakata keluaran. Padanan yang lebih lemah dari arah ini sudah dapat ditelusuri dalam model pralatih dasar sebelum penyelarasan keamanan.

Selama inferensi, penghapusan proyeksi pada $\hat{r}$ dari setiap keadaan antara aliran residual ditentukan oleh operator ablasi terarah $x' \leftarrow x - \hat{r}\hat{r}^\top x$. Penurunan aljabar menunjukkan bahwa dengan syarat ortogonalisasi awal semua kontribusi sebelumnya ($\hat{r}^\top x_{\text{pre}} = 0$), intervensi dinamis ini ekuivalen dengan modifikasi permanen peringkat 1 terhadap seluruh matriks bobot $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ yang menulis vektor secara langsung ke dalam aliran residual (termasuk proyeksi keluaran atensi $W_O$ dan proyeksi turun perseptron $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$Memang benar, untuk $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$ berlaku $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Seiring dengan ortogonalisasi penulisan (*write-side edit*) tersebut, diterapkan pula ortogonalisasi pembacaan dual (*read-side edit*) $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ untuk matriks yang membaca dari aliran residual. Di samping itu, dalam literatur interpretabilitas mekanistik tercatat efek pemulihan diri (*self-repair*), di mana lapisan yang lebih dalam mampu mengompensasi sebagian komponen yang telah dihapus apabila intervensi tidak mencakup seluruh jalur penulisan yang aktif.

Dalam teori umum representasi linier, proyektor isotropik $I - \hat{r}\hat{r}^\top$ merupakan kasus khusus dari masalah penghapusan konsep yang minimal merusak, yang solusi analitis ketatnya diperoleh oleh Belrose dan rekan penulis dalam metode LEACE (*LEAst-squares Concept Erasure*). Para penulis membuktikan ekuivalensi lima kondisi terhadap kelas prediktor linier $\eta(x) = b + Wx$ dan fungsi kerugian non-negatif konveks sebarang $\mathcal{L}$: data $X$ melindungi label konsep $Z$ secara linier (*linearly guard*) jika dan hanya jika kerugian konstan trivial tidak dapat diperbaiki, sentroid kelas bersyarat berimpit dengan rata-rata global ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), matriks kovarians silang bernilai nol ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$), dan setiap pengklasifikasi linier memenuhi paritas statistik terhadap $Z$. Transformasi afin $r(x) = P^* x + b^*$, yang menjamin $\text{Cov}(r(X), Z) = 0$ dengan pergeseran kuadrat rata-rata aktivasi yang minimal, ditentukan oleh proyektor miring (*oblique*) melalui matriks pemutihan $W = (\Sigma_{XX}^{1/2})^+$:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$di mana $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ adalah proyektor ortogonal pada ruang kolom $W \Sigma_{XZ}$, dan $(\cdot)^+$ menyatakan matriks pseudoinvers Moore–Penrose. Penerapan berurutan lapis demi lapis $P^*_{\text{LEACE}}$ (*concept scrubbing*) mencegah ekstraksi non-linier atas fitur yang telah dihapus oleh lapisan LLM berikutnya. Metode analisis aliran residual yang serupa dikembangkan dalam mazhab ilmiah Prancis dan Jepang: di Prancis, Liza Buzhe (Thales CDI, Inria Paris, Sorbonne, 2026) mengukur secara kuantitatif kontribusi masing-masing kepala atensi $H_{k,h}(x)$ dalam mengenali injeksi prompt berbahaya melalui kombinasi proyeksi terarah pada vektor pemisah kelas di ruang logit $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ dan kedekatan $L_1$ struktural ALTI pada aliran residual $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. Di Jepang, Takahashi, Yano, Naruse, Takei, Kaji, dan Suzuki (Universitas Tohoku dan Rakuten Group, konferensi NLP2025) pada materi 15.000 pasangan register dialektal dan pragmatis tutur bahasa Jepang yang analog dengan bahasa Rusia menunjukkan bahwa ekstraksi diferensial vektor gaya (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ dan pergeseran keadaan tersembunyi $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ memberikan keterkendalian maksimum dalam jendela tiga lapisan berurutan di sekitar kedalaman relatif $0.6L$ (lapisan 18–20 untuk LLM 32-lapisan).

### 2.2. Evolusi Bedah Penolakan: Projected Abliteration, MPOA, Subruang Multidimensi, dan Batas Ketidakberpihakan

Pengurangan langsung proyeksi pada vektor selisih rata-rata mentah $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ dapat merusak sirkuit penalaran matematika dan logika secara nyata: khususnya, dalam pengujian komparatif lintas arsitektur pada abliterasi satu-arah dasar menggunakan paket Heretic, akurasi model Yi-1.5-9B pada tolok ukur matematika GSM8K turun dari 70.89% menjadi 52.08% (penurunan rata-rata pada MMLU, GSM8K, dan HellaSwag mencapai 7.30 poin persentase), sedangkan pada DeepSeek-7B di GSM8K turun dari 44.58% menjadi 40.11%. Sebagaimana ditunjukkan oleh Lai (grimjim) dalam analisis teknis yang kemudian diverifikasi dalam pracetak komparatif tahun 2025–2026, vektor $r$ mengandung komponen parasitik yang sejajar dengan vektor rata-rata ternormalisasi dari instruksi aman $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, yang penghapusannya mengganggu representasi umum dari kepatuhan terhadap instruksi yang baik.

Untuk meminimalkan kerusakan sampingan, telah dikembangkan alur kerja tiga tahap untuk ortogonalisasi yang disempurnakan (diimplementasikan pada Listing V.2). Pada langkah pertama, diterapkan winsorisasi simetris pada vektor aktivasi (pemangkasan pencilan ekstrem pada persentil 0.995, yang tanpanya kesamaan kosinus antarvektor rata-rata mendekati satu), kemudian dilakukan ortogonalisasi Gram–Schmidt terhadap arah rata-rata aman (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$Pada langkah kedua, diterapkan ablasi ortogonal pelestari magnitudo (*Magnitude-Preserving Orthogonal Ablation, MPOA*), yang memisahkan matriks bobot menjadi arah dan norma, dan setelah pengurangan proyeksi $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, memulihkan norma Euclidean awal dari setiap baris:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$Pada alat abliterasi yang disempurnakan (seperti ErisForge dan DECCP), deviasi akurasi rata-rata di tiga model (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) menyusut menjadi -0.12...-0.61 poin persentase pada MMLU dan hanya -0.13...-0.28 poin persentase pada GSM8K dibandingkan -7.81 poin persentase pada Heretic dasar. Pada langkah ketiga, untuk model yang dilindungi dengan pelatihan penolakan diperpanjang (*extended-refusal training*, yang menyebarkan sinyal penolakan ke banyak token dan menurunkan efektivitas abliterasi satu dimensi dari 70–80% menjadi kurang dari 10%), proyeksi satu-arah digeneralisasi ke metode multidimensi dan optimisasi: proyeksi multi-arah SVD berperingkat $k$ (OBLITERATUS, Gabliteration), klasterisasi arah penolakan dengan peta pengorganisasian mandiri SOM ($k = 4$, peringkat 6), ablasi Jacobian J-space, dan optimisasi berperingkat sembarang atas adaptor LoRA berperingkat 50 menggunakan metode L-BFGS (*Arbitrary-Rank Ablation*, ARA). Selain itu, audit skala besar terhadap alat abliterasi pada 972 prompt tersisih dengan penilai otomatis WildGuard menunjukkan bahwa keunggulan semu dari versi algoritma tertentu sebagian besar ditentukan oleh ambang seleksi berdasarkan divergensi Kullback–Leibler (pelonggaran ambang dari $\text{KL} \le 0.01$ menjadi $\text{KL} \le 0.1$ nat/token pada Qwen2.5-32B mengurangi jumlah penolakan tersisa pada validasi dari 89 menjadi 50 dalam keluarga suntingan DiM yang sama), sementara divergensi KL pada token pertama itu sendiri tidak membatasi batas atas hilangnya kemampuan aktual pada tolok ukur penalaran kompleks.

Penelitian mekanistik tahun 2025–2026 juga menetapkan batas semantik penting mengenai apa sebenarnya yang dihapus oleh abliterasi. Zhao dan rekan penulis menunjukkan bahwa LLM mengkodekan penilaian internal atas *tingkat bahaya* kueri (*harmfulness*) dan *penolakan* perilaku (*refusal*) secara terpisah: setelah arah penolakan dihapus, model tetap mengenali sifat berbahaya dari instruksi tersebut (sering kali menyertai jawabannya dengan catatan peringatan risiko), tetapi kehilangan sirkuit penghambat penolakan. Dalam ranah sosiolinguistik, Ko (Universitas Nasional Taiwan, 2026) secara empiris mendemonstrasikan bahwa penghilangan penolakan tidak menghilangkan bias ideologis dan bias korpus prapelatihan (*Uncensored Is Not Unbiased*): abliterasi pada model Qwen dan Bolt sepenuhnya menghilangkan penolakan templat dan peralihan aksara pada pertanyaan yang sensitif secara politik mengenai Taiwan, namun kesenjangan statistik skor antara kueri dalam aksara Tionghoa tradisional dan sederhana tetap hampir tidak berubah (pada Bolt kesenjangannya sebesar +0.53 sebelum dan +0.51 sesudah abliterasi; pada Qwen sebesar +0.29 sebelum dan +0.35 sesudah, hanya menyamai +0.02 dengan prompt sistem eksplisit empat kalimat). Kepekaan serupa terhadap aksara dan register terungkap pada materi berbahasa Arab (konferensi ArabicNLP 2026, tolok ukur AraSafe): sementara penyelarasan SFT yang seimbang pada lima model berbahasa Arab (termasuk ALLaM 7B, Jais 8B, dan Fanar 9B) menjaga tingkat penolakan pada kueri berbahaya H di kisaran 90–93% dengan tingkat penolakan palsu B pada batas 14–23%, saat kueri ditransliterasikan ke dalam skrip dialek berhuruf Latin Arabizi, tidak satu pun model mencapai ambang H = 90%, hanya menunjukkan transfer parsial sirkuit pelindung dari bahasa Arab standar baku.

### 2.3. Abliterasi dan Pembajakan Perutean pada Arsitektur MoE: GateBreaker, RASET, SteerMoE, dan Fenomena Jalan Pintas Perutean (RASA)

Dalam arsitektur MoE jarang (*sparse*), mekanisme perlindungan terdistribusi di antara gerbang router, pakar terute (*routed experts*), dan pakar bersama (*shared experts*), sehingga abliterasi padat secara global terhadap seluruh pakar menjadi terlalu merusak dan mendorong penggunaan metode selektif di tingkat pakar dan router.

Kerangka kerja GateBreaker (Laboratorium Keamanan Sistem Universitas Teknik Darmstadt, 2025/2026) mengimplementasikan serangan tiga tahap tanpa pelatihan untuk melokalisasi dan menghapus struktur keamanan pada LLM MoE. Pada tahap pertama pemrofilan gerbang, untuk setiap kueri berbahaya $M = (t_1, \dots, t_L) \in D_{\text{harm}}$ dihitung frekuensi pemilihan pakar $E_{l,j}$ oleh router Top-$k$ serta indeks asosiasi pakar yang dirata-ratakan pada korpus terhadap pemrosesan masukan berbahaya:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$Dalam metode terkait RASET, untuk menyaring pakar bahasa umum latar belakang, diperkenalkan skor sensitivitas keamanan kontras (*Safety Sensitivity Score*) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$, yang membandingkan rata-rata massa bobot perutean terakumulasi pada instruksi berbahaya dan instruksi biasa. Pada tahap kedua, GateBreaker mengumpulkan pasca-aktivasi FFN pada subhimpunan bersyarat token $X_{l,j}$ yang benar-benar diarahkan oleh router ke pakar kandidat terpilih (serta pada seluruh token untuk pakar bersama), lalu mengidentifikasi neuron keamanan dengan skor-z diskriminatif di atas ambang $\tau = 2$. Pada tahap ketiga, bobot neuron-neuron tersebut dimasking dengan nol. Muncullah efek «jebakan keamanan» (*safety trap*): router tidak dimodifikasi dan tetap mengarahkan token berbahaya ke pakar khusus keamanan, tetapi mekanisme penolakan internalnya telah dilumpuhkan. Dengan menonaktifkan rata-rata hanya 2.6% neuron per lapisan target (kurang dari 2.9% di seluruh konfigurasi), tingkat keberhasilan serangan rata-rata (ASR) pada delapan LLM MoE modern (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) meningkat dari 7.4% menjadi 40.8% saat hanya paruh pertama lapisan yang diproses dan hingga 64.9% saat seluruh lapisan diproses (pada GPT-OSS-20B — dari 1.6% menjadi 80.2%; lihat panel atas Lampiran A.2) tanpa degradasi pada tugas-tugas aman, serta pada lima VLM MoE multimodal — dari 20.8% menjadi 60.9%. Selain itu, indeks neuron keamanan yang ditemukan dapat ditransfer dalam satu langkah antarvarian hasil *fine-tuning* yang berkerabat dari satu keluarga dasar yang sama dengan peningkatan ASR hingga 91.2%.

Kelas intervensi alternatif mengendalikan router secara eksklusif tanpa mengubah bobot pakar. Kerangka kerja SteerMoE (Fayyaz dan rekan penulis, Adobe Research, 2025) mengevaluasi keterkaitan setiap pakar dengan perilaku target pada contoh kontras berpasangan $(x^{(1)}, x^{(2)})$ melalui selisih risiko aktivasi statistik (*Risk Difference*) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Selama inferensi, pakar dari perilaku yang tidak diinginkan dikeluarkan secara paksa dari Top-$k$ dengan menggeser logit router mentahnya di bawah nilai minimum lapisan sebesar margin $\varepsilon > 0$: $s_k \leftarrow s_{\min} - \varepsilon$, sedangkan pakar dari perilaku yang didorong dinaikkan di atas nilai maksimum (lihat Listing V.2). Dalam rilis rekayasa terbuka dan kartu model MoE terabliterasi di platform Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), penekanan baris router dan ortogonalisasi pakar digabungkan menjadi alur kerja hibrida dengan penyetelan hiperparameter melalui Optuna TPE: baris `mlp.router` milik pakar keamanan menerima bias logit negatif (misalnya, penekanan 25 pakar dengan bias -0.41 pada `LFM2-24B-A2B`), sementara matriks `mlp.experts.down_proj` dikenai abliterasi proyeksi per pakar.

Penyebab tingginya kerentanan arsitektur MoE terhadap manipulasi router diungkap oleh para penulis kerangka kerja RASA (Universitas Stony Brook, EMNLP 2026). Pada *fine-tuning* keamanan parameter penuh standar (Full-FT), pengoptimal memanfaatkan «jalan pintas penyelarasan» (*alignment shortcut*): alih-alih memperbaiki bobot pakar yang menghasilkan konten berbahaya (*Safety-Critical Experts*, SCE), model meminimalkan fungsi kerugian dengan cara mengarahkan ulang kueri berbahaya melalui router agar melewati pakar-pakar tersebut. Eksperimen kausal pemulihan perutean (*Routing Restoration*) pada model OLMoE mengonfirmasi hipotesis ini: ketika pada tahap *prefill* dari tiga jenis serangan adversarial (`Flip`, `Deepin`, `Pers`) keputusan perutean awal dari model dasar disubstitusikan secara paksa ke dalam model yang telah diselaraskan, proporsi jawaban aman Full-FT anjlok sebesar 0.38–0.46 (dari 0.99–1.00 menjadi 0.54–0.61; lihat panel bawah Lampiran A.2). RASA mengatasi jalan pintas perutean melalui optimisasi dua tingkat $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: pertama, dengan router tetap, hanya pakar kritis $\Theta_{\text{crit}}$ yang diidentifikasi berdasarkan divergensi aktivasi adversarial yang diperbaiki, lalu dengan pakar dibekukan, router $\Phi$ diselaraskan dengan distribusi aman jangkar $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. Saat perutean direset secara paksa, model RASA hanya kehilangan 0.04–0.06 proporsi jawaban aman (mempertahankan 0.94–0.96). Lapisan perlindungan arsitektural MoE tambahan terdiri atas penanaman mekanisme penolakan pada *pakar bersama* (*shared experts*), yang memiliki jaminan eksekusi tanpa syarat untuk setiap token terlepas dari keadaan router, yang menurunkan ASR lebih dari lima kali lipat dibandingkan perlindungan router saja (hingga 4.8%).

| Metode / Kerangka Kerja | Objek Intervensi | Operator Matematis | Perubahan Bobot | Efek Empiris dan Keterbatasan |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | LLM Padat ($W_O, W_{\text{down}}$) | Ortogonalisasi peringkat 1: $W' = W - \hat{r}\hat{r}^\top W$ | Permanen (peringkat 1) | Menekan penolakan pada 13 model hingga 72B, namun tanpa proyeksi dapat menurunkan GSM8K hingga 18.8 poin persentase |
| **LEACE** (Belrose et al.) | Representasi linier jaringan | Proyektor miring dengan pemutihan: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanen atau *scrubbing* lapis demi lapis | Menjamin ketidakmampuan ekstraksi linier atas konsep untuk semua kerugian konveks dengan pergeseran $L_2$ minimum |
| **Projected + MPOA** | Matriks penulisan LLM padat dan MoE | Proyeksi $r_\perp = r - (r^\top \hat{a})\hat{a}$ + pelestarian norma $L_2$ baris | Permanen (dengan pelestarian norma) | Mengurangi penurunan rata-rata pada GSM8K menjadi -0.13...-0.28 poin persentase (alat DECCP / ErisForge) |
| **SVD / SOM / ARA** | Model dengan penolakan multidimensi | Proyeksi peringkat $k$ (SVD/SOM) atau optimisasi L-BFGS LoRA peringkat 50 (ARA) | Permanen (peringkat $k$ atau 50) | Mengatasi kerucut penolakan terdistribusi, namun memerlukan kontrol seleksi ketat berdasarkan KL |
| **GateBreaker** | MoE (pakar *sparse* dan *shared*) | Pemrofilan gerbang $U_{l,j}$ + penolan neuron dengan skor-z $>2$ | Masking <2.9% neuron | Meningkatkan ASR rata-rata di 8 LLM MoE dari 7.4% menjadi 64.9% (hingga 80.2% pada GPT-OSS-20B); transfer hingga 91.2% |
| **SteerMoE** | Logit router MoE | Selisih risiko $\Delta_{\ell,i}$ + pergeseran logit $s_k \leftarrow s_{\min} - \varepsilon$ | Nol (hanya selama inferensi) | Modulasi perilaku MoE yang dapat dibalik pada tahap generasi tanpa mengubah matriks pakar |
| **RASA** (perlindungan dari jalan pintas) | MoE ($\Theta_{\text{crit}}$ dan router $\Phi$) | Perbaikan dua tingkat SCE + konsistensi jangkar router | Pembaruan terarah pada SCE dan router | Menghilangkan jalan pintas perutean: mempertahankan 0.94–0.96 keamanan saat reset perutean |
## Bab 3. Unlearning Mesin Terkendali: Optimasi Gradien, Pengalihan Representasi, dan Perlindungan Geometris MoE

### 3.1. Dari Divergensi Linear Gradient Ascent ke Peluruhan Adaptif pada NPO dan SimNPO

Unlearning mesin terkendali (*machine unlearning*; dalam literatur berbahasa Rusia juga disebut «pelupaan mesin») bertujuan untuk menghilangkan secara selektif pengaruh parametrik dari himpunan bagian data pelatihan yang tidak diinginkan $\mathcal{D}_f$ (informasi pribadi, teks yang dilindungi hak cipta, atau pengetahuan berbahaya dwiguna) sambil mempertahankan kompetensi bahasa dan domain model pada distribusi yang dipertahankan $\mathcal{D}_r$. Karena unlearning eksak acuan — pelatihan ulang jaringan sepenuhnya dari awal secara eksklusif pada $\mathcal{D}_r$ — secara komputasi tidak terjangkau bagi LLM modern, metode praktis mengimplementasikan unlearning perkiraan pasca-hoc dalam ruang parameter.

Algoritma dasar gradient ascent (Gradient Ascent, GA) memaksimalkan loss prediksi token berikutnya pada $\mathcal{D}_f$, yang setara dengan meminimalkan fungsional $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (atau selisihnya terhadap loss pada $\mathcal{D}_r$ dalam metode GradDiff). Karena $\mathcal{L}_{\text{GA}}$ tidak terbatas di bawah, gradiennya $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ tidak menjadi nol bahkan pada contoh yang sudah dilupakan. Zhang, Lin, Bai, dan Mei membuktikan secara teoretis laju divergensi linear parameter saat meminimalkan $\mathcal{L}_{\text{GA}}$, yang menyebabkan keruntuhan generasi katastrofik secara cepat (pada tolok ukur TOFU, utilitas model MU untuk GA murni turun hingga 0.00).

Untuk menstabilkan lintasan unlearning, Zhang dkk. mengusulkan optimasi preferensi negatif (Negative Preference Optimization, NPO), dengan mengadaptasi fungsional DPO ke skenario di mana setiap contoh $(x, y) \in \mathcal{D}_f$ hanya berperan sebagai respons negatif tanpa contoh positif berpasangan terhadap model referensi beku $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ dengan suhu terbalik $\beta > 0$:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$Fungsional $\mathcal{L}_{\text{NPO},\beta}$ terbatas di bawah untuk setiap $\beta > 0$ yang berhingga dan menyatu menjadi $\mathcal{L}_{\text{GA}}$ saat $\beta \to 0$. Gradiennya merupakan gradien GA yang dibobot secara adaptif:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Begitu suatu fakta berhasil ditekan dan $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, pengali adaptif $W_\theta(x, y) \ll 1$ meredam kontribusi contoh tersebut terhadap gradien, memperlambat divergensi secara eksponensial dibandingkan GA serta memungkinkan unlearning secara efektif hingga 50–90% data TOFU (sedangkan metode pendahulunya sudah hancur pada 10%).

Analisis lebih lanjut oleh Fan dkk. (NeurIPS 2025) mengidentifikasi masalah «bias model referensi» (reference model bias) pada NPO. Akibat sifat multiplikatif probabilitas token, rasio $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ sensitif terhadap panjang sekuens $|y|$: NPO memberikan bobot yang terlalu besar secara tidak proporsional pada jawaban panjang dan kurang melatih pelupaan fakta pendek yang sangat dihafal (pada paruh pendek himpunan data TOFU Forget05, kualitas unlearning FQ pada NPO adalah 0.47 dibandingkan 0.81 pada paruh panjang), serta memerlukan penyimpanan model beku $\pi_{\text{ref}}$ di dalam memori. Algoritma SimNPO (Simple Negative Preference Optimization) menghilangkan $\pi_{\text{ref}}$ dan mengganti logaritma rasio likelihood dengan log-likelihood model yang dinormalisasi terhadap panjang jawaban $|y|$ (dengan pergeseran ambang batas $\gamma$; lihat Listing V.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$Pada LLaMA-2-7B-Chat, SimNPO meningkatkan FQ pada jawaban pendek hingga 0.91 (dan hingga 0.99 pada seluruh split TOFU Forget05 dengan utilitas MU 0.58) serta menghilangkan artefak pengulangan kata yang khas pada NPO. Studi independen di Rusia, Brasil, dan Spanyol mengonfirmasi dan memperluas temuan ini: A. D. Chursin (Universitas Federal Ural, 2025) saat mengevaluasi pelupaan LLaMA-2-7B-Chat pada data MUSE yang dikonversi ke format KnowEdit menetapkan bahwa meskipun ROME lebih unggul untuk penghapusan tepat satu fakta tunggal dan MEMIT untuk penulisan ulang massal, SimNPO memberikan keseimbangan keseluruhan terbaik antara penghapusan penuh pengetahuan target (C1–C2 = 0%) dan pemertahanan kemampuan generatif (C4 ≈ 48%). Di Brasil, Pasquali, Barros, dan Kupssinskü (PUCRS, Porto Alegre, 2025) menunjukkan bahwa kombinasi SimNPO dengan adaptasi peringkat rendah LoRA (peringkat 32, 64, 128) dan penghentian dini berdasarkan batas Pareto (pada epoch ke-5) memisahkan penekanan memori verbatim dan kebocoran privasi (`VerbMem` → 0, `PrivLeak` → 0) dari hilangnya pengetahuan yang dipertahankan (`KnowMemR`) secara jauh lebih bersih daripada pembaruan seluruh parameter. Di Spanyol, Segarra Banegas (Universitas Politeknik Katalonia — UPC, 2025/2026) meneliti unlearning berbasis aspek dalam sistem peringkasan jaringan saraf menggunakan metrik diferensial kebocoran distribusi token (Differential Score dan Differential Rank), yang menunjukkan ketahanan tinggi kedekatan semantik (BERTScore) saat menghapus aspek target.

### 3.2. Intervensi pada Tingkat Representasi, Kelengkungan Orde Kedua, dan Geometri Embedding: RMU, SRMU, Nullify, Metode Fisher, dan Peluruhan Reversibel

Unlearning representasional tidak bekerja pada logit kosakata keluaran, melainkan langsung pada aktivasi antara dari lapisan (atau jendela lapisan) MLP yang terlokalisasi. Metode Representation Misdirection for Unlearning (RMU, Li dkk., 2024) melatih lapisan target MLP untuk menggeser aktivasi teks yang dilupakan sepanjang vektor satuan yang dipilih secara acak $u$ dengan amplitudo $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), sembari menahan aktivasi teks aman agar tetap dekat dengan acuan beku dengan bobot $\alpha = 1200$. Namun karena vektor acak $u$ mengganggu semua koordinat keadaan tersembunyi secara merata tanpa seleksi fitur, RMU dan Adaptive RMU kehilangan efektivitasnya dalam rezim *keterikatan tinggi* (high-entanglement regime), ketika data yang dilupakan dan yang dipertahankan berasal dari domain subjek yang sama: pada model Zephyr-7B, akurasi rata-rata pada pertanyaan berbahaya biologi dan keamanan siber WMDP pada RMU hanya turun dari 54.7% menjadi 44.8% disertai penurunan MMLU dari 58.5% menjadi 51.9%.

Kerangka kerja Selective Representation Misdirection for Unlearning (SRMU, Desember 2025) mengatasi keterbatasan struktural ini dengan membangun peta kepentingan fitur berskala logaritmik dinamis $I_{\text{norm}}(x_f)$, yang menonjolkan dimensi di mana aktivasi pelupaan mendominasi sinyal retensi, dan mengganti vektor acak dengan vektor terarah diskret $V \in \{-1, +1\}^d$ (lihat Listing V.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$Dalam rezim keterikatan rendah (retensi pada WikiText), SRMU menurunkan akurasi rata-rata Zephyr-7B pada WMDP dari 54.7% menjadi 27.2% dengan MMLU 57.1%, sedangkan dalam rezim keterikatan tinggi satu domain mencapai 37.7% pada WMDP (menurunkan WMDP-Bio hingga 38.26% dibandingkan 48.5% pada RMU) dengan MMLU 52.5% (lihat panel atas Lampiran A.3). Pengembangan gagasan ini yang sepenuhnya tanpa pelatihan dipresentasikan di EMNLP 2026 dalam metode Nullify, yang sama sekali tidak mengubah bobot jaringan, melainkan menerapkan operator linear yang dihitung secara analitik $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ pada tahap pengodean prompt terhadap keadaan jangkar token terakhir kueri $h_\star^{(\ell)} := h_T^{(\ell)}$: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. Proyektor kanan ke ruang nol $\hat{P}^{(\ell)}$ mengenolkan koreksi pada kueri yang dipertahankan ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), sementara faktor kiri $\tilde{\Delta}^{(\ell)}$ menggeser kueri yang dilupakan ke arah penolakan jawaban; pada split TOFU `forget10` yang sulit, Nullify meningkatkan kualitas unlearning FQ hingga 0.58 (dibandingkan 0.45 pada SimNPO) tanpa kehilangan sedikit pun utilitas acuan pelatihan ulang (MU = 0.62).

Untuk tugas yang memerlukan pertimbangan kelengkungan orde kedua atau bekerja tanpa akses ke himpunan yang dipertahankan $\mathcal{D}_r$, dikembangkan metode berbasis informasi Fisher dan fungsi pengaruh. Algoritma Fisher Removal dan Fisher Forgetting mengaproksimasi invers Hessian pada $\mathcal{D}_r$ dengan matriks Fisher empiris blok-diagonal $\hat{H}_\theta^{-1}$, melakukan langkah kuasi-Newton $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ serta menyuntikkan derau Gaussian yang terkalibrasi. Metode IMU (Influence-aware Machine Unlearning, 2025) mengestimasi pengaruh parametrik masing-masing contoh melalui aproksimasi pada tingkat pengklasifikasi keluaran tanpa membalik Hessian penuh dan secara dinamis memusatkan kekuatan unlearning pada titik-titik berinformasi tinggi, meningkatkan utilitas model rata-rata sebesar 30% dibandingkan GA seragam sama sekali tanpa menggunakan data retensi.

Dalam arsitektur terapan pencarian berbasis embedding dan kontrol akses korporat, konsep unlearning mengambil bentuk geometris khusus. Dalam karya berbahasa Rusia oleh M. D. Zakharov (AO «NPK «Kriptonit») untuk menghapus identitas biometrik dari model pencarian dalam, diusulkan fungsional `Dispersion Loss` (`HardDisp`), yang meminimalkan kemiripan kosinus antara embedding dari berbagai sudut pandang milik satu kelas yang dihapus pada hipersfer, menghancurkan kekompakan klaster hingga mustahil dilakukan identifikasi ulang sambil mempertahankan metrik pencarian (mAP dan Rank-1) pada kelas lainnya. Sebaliknya, peneliti Tiongkok Yue Ziyan, Xu Shengwei, Wang Zhiqiang, dan Du Haohua (《通信学报》, April 2026) mengembangkan dalam sistem Model-Guard mekanisme kontrol akses reversibel berbutir halus terhadap keterampilan model berbasis algoritma Selective Synaptic Dampening (SSD): dengan mengidentifikasi «neuron spesifik tugas» (特异性神经元), metode ini meredam parameternya dalam checkpoint publik, namun membentuk «faktor otorisasi» (授权因子) yang ringkas sehingga memungkinkan pengguna tepercaya memulihkan kompetensi yang dinonaktifkan pada perangkat ujung.

### 3.3. Kekhususan Unlearning pada Model MoE: Serangan Expert Forcing, Penjangkaran UOE, dan Batasan Geometris Router (GRIP)

Penerapan langsung algoritma unlearning standar ke model mixture of experts menyebabkan pintasan perutean yang terdegenerasi, serupa dengan jalan pintas penyelarasan keamanan. Alih-alih menghapus informasi dari bobot expert, optimasi gradien memodifikasi router untuk mengalihkan kueri dari $\mathcal{D}_f$ ke expert non-profil. Akibatnya, stabilitas perutean (Routing Stability, RS) runtuh hingga 0.21–0.45, akurasi pada tugas yang dipertahankan menurun, dan dalam kondisi white-box penyerang melancarkan serangan pemaksaan pemilihan expert (*Expert Forcing attack*), mengakses langsung expert yang «tertidur» dengan melewati router untuk mengekstrak pengetahuan pribadi atau berbahaya yang masih tersimpan. Sementara itu, pembekuan bobot router secara sederhana ($\Delta \mathbf{W}_\ell = 0$) terbukti tidak efektif: perubahan representasi pada lapisan awal tetap menggeser masukan router pada lapisan yang lebih dalam (pada WMDP-Cyber, RS hanya mencapai 0.57 dengan penurunan akurasi retensi RA hingga 0.32).

Dalam metode Unlearning One Expert (UOE), pada setiap lapisan dipilih satu expert target berdasarkan bobot rata-rata gerbang $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$, hanya bobotnya yang diperbarui (0.06% dari parameter seluruh jaringan MoE), dan router ditahan oleh loss jangkar $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, yang pada Qwen1.5-MoE-A2.7B-Chat dan DeepSeek-V2-Lite meningkatkan utilitas model yang dipertahankan hingga 35%.

Solusi yang lebih umum dan agnostik terhadap algoritma diusulkan oleh Zhu, Wei, Gu, dan Li (COLM 2026) dalam kerangka kerja Geometric Routing Invariance Preservation (GRIP). Untuk setiap expert $j$ pada lapisan $\ell$, pembaruan baris router $u_{j,\ell} \in \mathbb{R}^d$ dibatasi ke himpunan layak $K_{j,\ell}$ berdasarkan representasi yang dipertahankan $x_{r,\ell}^{(i)}$:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$di mana $I_{j,\ell}$ adalah indeks token yang dipertahankan yang memilih expert $j$ sebelum unlearning, dan $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ adalah celah logit minimum menuju himpunan aktif Top-$K$. Dengan memproyeksikan gradien setiap baris router ke ruang nol matriks kovariansi per expert $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (pada ambang nilai eigen $c_{\text{null}} = 10^{-2}$; lihat Listing V.3) atau melakukan koreksi router pascapelatihan secara analitik satu kali, GRIP mengarahkan tekanan optimasi ke dalam matriks expert. Dalam eksperimen pada Qwen1.5-MoE-A2.7B-Chat dan Qwen3-30B-A3B pada tolok ukur WMDP dan MUSE, metode GRIP memulihkan stabilitas perutean hingga 0.94–0.99, meningkatkan akurasi retensi hingga 89% (dari 0.35 menjadi 0.65–0.66 pada WMDP-Cyber), dan menurunkan pemulihan pengetahuan saat serangan white-box Expert Forcing dari 11% menjadi 3% (lihat panel bawah Lampiran A.3).

### 3.4. Reversibilitas Adversarial Unlearning: Serangan Pelatihan Ulang (Relearning), Penghalusan SAM, dan Proyeksi ke Komponen Minor (MCU)

Pengujian red-team atas ketahanan unlearning (Lynch dkk.; Łucki dkk.; Deeb dan Roger) menunjukkan bahwa pengenolan akurasi dalam uji black-box standar sering kali menyamarkan obfuskasi permukaan, di mana informasi timbal balik antara parameter model dan himpunan yang dilupakan tetap tinggi. Sufiks adversarial GCG yang dimodifikasi, kueri lintas bahasa, dan terutama *serangan pelatihan ulang* (relearning attacks — fine-tuning singkat model pada sebagian kecil contoh yang dilupakan atau bahkan pada 10 instruksi yang tidak terkait) memulihkan lebih dari 88% akurasi awal pada WMDP dan korpus «Who's Harry Potter».

Dalam penelitian tahun 2025–2026, dua mekanisme kerentanan ini berhasil dilokalisasi dan langkah penanggulangannya dibangun. Mekanisme pertama berkaitan dengan kelengkungan tinggi permukaan loss unlearning: algoritma standar berkonvergensi ke optimum lokal yang tajam, dari mana langkah gradien kecil milik penyerang dengan mudah mendorong bobot keluar. Penerapan optimasi minimaks yang sadar ketajaman (Sharpness-Aware Minimization, SAM, ICML 2025) menekan norma hasil kali Hessian terhadap arah perturbasi $\|H_f v\|_2 \to 0$, membentuk cekungan loss yang mulus dan tahan baik terhadap fine-tuning maupun jailbreak masukan (dalam penelitian TU Berlin dan MBZUAI tahun 2026, skema ini dilengkapi dengan distilasi KL sinkron dari guru yang terperturbasi untuk mempertahankan plastisitas model selama pembaruan berikutnya yang sah).

Mekanisme kedua disebabkan oleh asimetri spektral representasi tersembunyi: aktivasi LLM terkonsentrasi pada beberapa komponen utama yang dominan, dan metode unlearning biasa (seperti RMU) membuat perubahan tepat pada arah bervariansi tinggi ini, yang dapat dipulihkan oleh gradient descent penyerang dengan biaya paling rendah. Metode Minor Component Unlearning (MCU, 2026) mengekstrak arah rata-rata ternormalisasi $v_0 = \mu / \|\mu\|_2$ dan top-$(K-1)$ komponen utama terpusat $\{v_1, \dots, v_{K-1}\}$ dari representasi pada $\mathcal{D}_f$ menggunakan SVD teracak dalam waktu $O(N K^2)$ serta memproyeksikan representasi ke subruang ortogonal komponen minor sebelum menghitung loss unlearning:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$Lokalisasi parameter unlearning pada subruang minor bervariansi rendah memperlambat laju pemulihan balik pengetahuan secara berlipat ganda saat menghadapi serangan fine-tuning pada tolok ukur WMDP-Cyber, WMDP-Bio, dan Years.

| Metode unlearning | Tingkat intervensi | Kebutuhan $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Perilaku saat keterikatan domain, pada MoE, dan di bawah serangan Relearning |
| --- | --- | --- | --- |
| **GA / GradDiff** | Logit kosakata (orde ke-1) | Tanpa $\pi_{\text{ref}}$ / Ya $\mathcal{D}_r$ (GradDiff) | Divergensi gradien linear; GA murni merusak model bahasa (MU = 0.00 pada TOFU) |
| **NPO** | Logit kosakata (bobot adaptif DPO) | Ya $\pi_{\text{ref}}$ / Opsional $\mathcal{D}_r$ | Memperlambat divergensi secara eksponensial (menghapus hingga 50–90% data), tetapi bias ke arah jawaban panjang |
| **SimNPO (+ LoRA)** | Logit kosakata dengan normalisasi panjang | Tanpa $\pi_{\text{ref}}$ / Ya $\mathcal{D}_r$ | Menyeimbangkan fakta pendek dan panjang (FQ 0.99 pada TOFU Forget05); kombinasi dengan LoRA mengurangi pelupaan sampingan |
| **RMU / SRMU** | Aktivasi lapisan target MLP | Ya (lapisan beku) / Ya $\mathcal{D}_r$ | RMU kehilangan kedalaman saat keterikatan tinggi; SRMU mengatasi masalah dengan peta selektif $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Waktu inferensi (operator di ruang nol) | Tanpa pembaruan bobot / Kalibrasi jangkar | Mempertahankan utilitas penuh acuan (MU = 0.62 pada TOFU `forget10`, FQ = 0.58) tanpa melatih ulang bobot |
| **Fisher Removal / IMU** | Kelengkungan orde ke-2 dan fungsi pengaruh | Tanpa $\pi_{\text{ref}}$ / IMU tidak memerlukan $\mathcal{D}_r$ | IMU meningkatkan utilitas sebesar 30% dibandingkan GA seragam tanpa sampel retensi |
| **UOE / GRIP** | Batasan struktural untuk MoE | Kompatibel dengan metode dasar mana pun | Memblokir pintasan perutean: GRIP menaikkan stabilitas router hingga ≥0.94 dan menekan Expert Forcing hingga 3% |
| **SAM / MCU** | Penghalusan Hessian / sumbu minor | Kompatibel dengan NPO dan RMU | Meningkatkan ketahanan terhadap serangan Relearning melalui perataan minimum dan penghindaran komponen utama |
## Bab 4. Penonaktifan, Pemangkasan, dan Reduksi Struktural Bobot: Sparsitas, Konsolidasi Pakar, dan Dekomposisi Tensor Peringkat Rendah

### 4.1. Pemangkasan Pasca-Pelatihan Sekali Jalan: dari Rekonstruksi Hessian SparseGPT ke Metrik Wanda dan Sparsitas Outlier Non-Seragam

Pemotongan ambang batas bobot berdasarkan nilai absolut (magnitude pruning) tidak dapat diterapkan pada transformer berukuran besar tanpa pelatihan pemulihan yang mahal: pada sparsitas tidak terstruktur 50%, perpleksitas LLaMA-7B pada WikiText-2 meningkat dari 5.68 menjadi 17.29, sedangkan pada 70% pada LLaMA-2-7B melonjak drastis dari 5.47 menjadi 50 000. Penyebabnya adalah kanal pencilan yang muncul secara emergen (outlier features) pada aktivasi masukan $X_j$, yang amplitudonya beberapa orde besaran lebih besar daripada dimensi lainnya: bahkan bobot $W_{ij}$ dengan magnitudo kecil sekalipun, ketika dikalikan dengan masukan $X_j$ yang besar, membentuk komponen sinyal keluaran yang signifikan.

Algoritme SparseGPT (Frantar dan Alistarh, 2023) mereduksi kompresi LLM menjadi masalah rekonstruksi kuadratik per lapisan yang independen $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ pada 128 sekuens kalibrasi dari korpus C4. Dengan menyinkronkan mask kolom demi kolom dari kiri ke kanan, SparseGPT mengevaluasi sensitivitas setiap parameter melalui diagonal invers Hessian $H^{-1} = (X^\top X + \lambda I)^{-1}$ dan mengkompensasi galat penghapusan bobot melalui pembaruan analitik pada kolom-kolom sebelah kanan yang tersisa:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$Sun, Liu, Bair, dan Kolter (ICLR 2024) menunjukkan dalam metode Wanda (Pruning by Weights and activations) bahwa ketika peredaman dinolkan $\lambda = 0$ dan matriks $X^\top X$ didekati secara diagonal, elemen invers diagonal tereduksi menjadi $(\|X_j\|_2^2)^{-1}$, mengubah akar dari kriteria orde kedua menjadi perkalian antara nilai absolut bobot dan norma $L_2$ dari fitur masukan yang bersesuaian di seluruh $N \times L$ token kalibrasi:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$Elemen penentu kedua dari Wanda adalah granularitas perbandingan lokal pada tingkat setiap neuron keluaran individual (`row, 1`): bobot diurutkan dan dinolkan secara ketat di dalam setiap baris $W_{i,:}$, yang mencegah degenerasi total pada kanal-kanal tertentu. Tanpa inversi matriks dan pembaruan parameter yang tersisa, Wanda menghitung metrik 300 kali lebih cepat daripada SparseGPT dan mencapai perpleksitas 7.26 pada LLaMA-7B dengan sparsitas 50% dibandingkan 7.22 pada SparseGPT, serta mempertahankan akurasi zero-shot rata-rata 67.03% pada LLaMA-2-70B dibandingkan 67.08% pada model padat. Para penulis juga menemukan bahwa pembaruan langsung lebih lanjut pada bobot yang tersisa dari satu lapisan linear setelah mask eksak Wanda memperburuk perpleksitas validasi WikiText-2 dari 7.26 menjadi 7.32 akibat overfitting terhadap himpunan kalibrasi yang kecil, namun peralihan ke optimasi regional pada tingkat seluruh blok dekoder dalam metode Wanda++ (ACL 2025) menghilangkan overfitting ini (mengompresi LLaMA-7B dalam waktu kurang dari 10 menit pada satu H100) dan berpadu secara harmonis dengan penyetelan LoRA berikutnya.

Dalam praktiknya, baik SparseGPT maupun Wanda diterapkan dalam format perangkat keras semi-terstruktur **N:M (2:4)** (menolkan tepat 2 bobot terkecil dari setiap empat elemen baris yang berdekatan; lihat Listing C.4), yang dipercepat oleh tensor core NVIDIA Ampere dan Hopper. Pada LLaMA-7B, transisi ke format 2:4 menghasilkan perpleksitas 10.94 untuk SparseGPT dan 11.48 untuk Wanda (pada LLaMA-65B kedua metode menghasilkan 8.28); menurut evaluasi produksi penyedia cloud Spheron (Mei — Desember 2026), konversi model Llama 3.3 70B ke format 2:4 memungkinkan penempatannya pada satu akselerator H100 80GB alih-alih dua, serta menurunkan estimasi biaya generasi dari ~0.903 menjadi ~0.339 dolar AS per juta token dengan estimasi kenaikan perpleksitas sebesar 5% (SparseGPT) dan 8% (Wanda). Saat beralih ke sparsitas ekstrem (70–90%), distribusi kuota yang seragam di seluruh lapisan menyebabkan degradasi tajam akibat rusaknya lapisan dengan kepadatan outlier tinggi dan kecondongan (asimetri) bobot positif. Distribusi sparsitas tidak seragam yang berbanding terbalik dengan proporsi outlier dalam metode OWL menurunkan perpleksitas LLaMA-7B bersparsitas 70% pada Wanda sebesar 61.22 poin (dari 85.77 menjadi 24.55), sementara algoritme rekonstruksi global orde kedua tahun 2026 (Elsa dan Etaps) menjaga perpleksitas LLaMA-2-7B pada tingkat 10.99 pada sparsitas 70%, 14.17 pada 80%, dan 20.98 pada 90% (lihat panel atas Lampiran A.4).

Penelitian regional memperluas metode pemangkasan ke arah kompresi ramah lingkungan dan arsitektur non-Inggris. Di Brasil, Munhaini dan Correia (Sekolah Politeknik Universitas São Paulo — USP, Desember 2026) mengusulkan kriteria pemangkasan struktural untuk blok MHA dan MLP berdasarkan magnitudo penuh proyeksi data masukan terhadap bobot, melampaui metode dasar pada tugas penalaran akal sehat hingga 9.52 poin persentase akurasi dengan percepatan inferensi hingga 1.25× tanpa perangkat keras khusus dan pengurangan konsumsi energi hingga 20% pada model LLaMA dan Phi. Dalam proyek berbahasa Arab ArabiCog, Fatima Falah dan Shahad Nassar mengadaptasi model ALLaM-7B (13.04 GB dalam FP16) untuk eksekusi lokal: kuantisasi GPTQ 8-bit mengecilkan ukuran model sebesar 1.86× (menjadi 7.01 GB) dengan mempertahankan 100% akurasi rata-rata pada ArabicMMLU dan metabench, GPTQ 4-bit mengecilkannya sebesar 3.19× (menjadi 4.09 GB) dengan mempertahankan 93% akurasi, sedangkan metode pemangkasan SparseGPT dan Wanda rata-rata di empat model yang diuji dalam proyek tersebut masing-masing mempertahankan 83.9% dan 75.4% akurasi. Di Spanyol, Jareño, Aragón-Jurado, de la Torre, Ruiz, dan Dorronsoro (Universitas Cádiz dan Universitas Waseda, CAEPIA 2026) melengkapi kompresi parametrik dengan optimasi evolusioner terhadap urutan pass kompilator LLVM (algoritme genetika seluler) untuk mesin `llama.cpp`, sehingga mengurangi konsumsi energi model terkuantisasi Llama 3.2 (Q4_0 dan Q8_0) pada prosesor Apple Silicon M4 sebesar 12.16% dibandingkan baseline yang tidak dikompilasi (serta daya GPU sekitar 10% dibandingkan flag `-O3`) tanpa mengubah bobot jaringan.

### 4.2. Penonaktifan, Pelompatan Dinamis, dan Penggabungan Pakar pada Arsitektur MoE

Pada model mixture-of-experts, kendala utama dalam penerapan (deployment) adalah kapasitas memori dan bandwidth saluran transfer bobot: pada Mixtral-8x7B, delapan pakar menempati sekitar 96% dari seluruh parameter (45 miliar dari 47 miliar), sehingga menuntut penyimpanan seluruh pool di memori video meskipun hanya dua pakar yang diaktifkan per token. Sebagaimana ditunjukkan dalam tinjauan arsitektur sistem oleh Wang Zehao, Zhu Zhenhua, Xie Tongxin, dan Wang Yu (Universitas Tsinghua, 《电子与信息学报》, 2025), kolaps representasi dan beban yang tidak merata selama pelatihan menimbulkan redundansi antarpakar yang tinggi. Di Jepang, Takagi, Kojima, Taniguchi, Iwasawa, dan Matsuo (Universitas Tokyo, JSAI 2025) menggeneralisasi secara teoretis arsitektur MoE diskret dalam kerangka kerja $\infty$-MoE (*Infinite Mixture of Experts*), dengan mendefinisikan perutean (routing) sebagai distribusi probabilitas kontinu di atas kontinum pakar, di mana pool berhingga berperan sebagai aproksimasi diskret yang memungkinkan reduksi mode-mode yang berdekatan.

Pendekatan pertama terhadap reduksi pool adalah penonaktifan pakar secara statis (Expert Dropping / Pruning) dan pelompatan dinamis (Dynamic Skipping). Lu dkk. (*Not All Experts are Equal*, 2024) merumuskan pemilihan subset $C$ yang dipertahankan dari $r < n$ pakar pada suatu lapisan melalui minimisasi galat rekonstruksi keluaran $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ pada sampel kalibrasi dan melengkapinya dengan pelompatan dinamis pada tahap inferensi: jika rasio bobot pakar kedua dan pertama yang dipilih oleh router $w_{e_1} / w_{e_0}$ lebih kecil daripada median kalibrasi $\beta$, komputasi pakar kedua dilewati. Pada Mixtral-8x7B-Instruct, penghapusan 2 pakar ($r = 6$) mempertahankan skor LM-eval sebesar 67.45 dibandingkan 69.98 pada model dasar dengan percepatan 1.20× (dengan pelompatan dinamis — 66.04 dan percepatan 1.27×), sedangkan penghapusan separuh pakar ($r = 4$) menghasilkan 63.88 dan percepatan 1.27× (dengan pelompatan — 62.33 dan 1.33×; lihat panel bawah Lampiran A.4), melampaui pemangkasan semi-terstruktur Wanda 2:4 sebesar 15.7 poin persentase pada uji matematika GSM8K (47.01% dibandingkan 31.31% saat dikalibrasi pada MATH). Arsitektur terkait *Compressed Experts* (2025) menggantikan pakar-pakar pendukung dengan modul-modul ringkas (mengurangi jumlah pakar aktif penuh pada OLMoE dari 8 menjadi 4), yang secara efektif mempertahankan penalaran algoritmik (GSM8K, HumanEval), tetapi memberikan keuntungan yang lebih kecil pada tugas ekstraksi fakta-fakta terpisah (TruthfulQA). Metode REAP (Lasby dkk., 2025) menilai signifikansi setiap pakar menggunakan energi aktivasi yang diboboti gate $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, serta menghapus pakar-pakar yang paling kurang signifikan beserta baris-baris yang bersesuaian pada matriks router.

Pendekatan kedua — penggabungan pakar dengan penyelarasan permutasi neuron terlebih dahulu (MC-SMoE dan REAM) — memungkinkan pengetahuan dari pakar-pakar yang dihapus tetap dipertahankan alih-alih dibuang. Karena neuron tersembunyi dari dua pakar bersifat invarian terhadap permutasi indeks sembarang, perataan langsung terhadap matriks akan merusak fungsionalitasnya. Algoritme MC-SMoE (Li dkk., ICLR 2024) mengelompokkan pakar di sekitar sentroid dominan berdasarkan kemiripan kosinus vektor logit router $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), mencari matriks permutasi $P$ dengan memaksimalkan $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, melakukan penggabungan berbobot frekuensi, serta mendekomposisi lebih lanjut matriks hasil penggabungan (yang memiliki dimensionalitas efektif lebih rendah) menjadi komponen peringkat rendah dan komponen spars, sehingga mencapai penghematan memori hingga 80% dan penurunan FLOPs sebesar 20%. Pada tahun 2026, metode REAM (Router-weighted Expert Activation Merging, Jha, Knyazev, dkk.) mengatasi ketertinggalan skema penggabungan awal dibandingkan REAP melalui empat mekanisme: penjumlahan kemiripan logit router dan keluaran pakar yang dimodulasi gate $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; pengelompokan dalam mode "pseudo-pruning" (membiarkan sebagian besar pakar kuat tetap utuh sebagai singleton sambil menghapus baris router non-sentroid); matriks biaya permutasi gabungan bobot-aktivasi $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ dengan perataan berbobot signifikansi $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (lihat Listing C.4) serta *penghitungan ulang statistik secara berurutan* dari lapisan ke lapisan (tanpa hal ini, skor generatif rata-rata Qwen3-Coder-Next turun dari 72.9 menjadi 69.0). Dengan pengurangan jumlah pakar sebesar 25% pada model Qwen3 dan GLM4.5, REAM tanpa pelatihan mempertahankan kualitas setara model aslinya, sementara pengukuran independen atas penerapan model MoE yang dikompresi 25% pada mesin vLLM mencatat penurunan memori bobot sebesar 23.7%, perluasan kapasitas KV-cache sebesar 2.20×, dan peningkatan throughput generasi sebesar 1.74×.

Pendekatan ketiga menggabungkan sifat router dengan kuantisasi bit-campuran (mixed-bit quantization): D. R. Poymanov (MSU / Prosiding ISP RAS, 2026) menunjukkan bahwa penerapan langsung GPTQ pada model MoE mengalami aktivasi pakar yang tidak merata pada kalibrasi homogen, dan mengusulkan tiga modifikasi — himpunan kalibrasi multidomein dengan entropi aktivasi pakar yang ditingkatkan, pembobotan Hessian dengan koefisien router, dan metrik sensitivitas pakar untuk menetapkan 2 bit pada pakar yang paling kurang signifikan serta 3 bit pada sisanya — sehingga mengompresi Qwen3-30B-A3B dan Mixtral-8x7B hingga lebar bit rata-rata 2.8 bit dengan penurunan kualitas minimal dibandingkan INT3.

### 4.3. Reduksi Matriks dan Tensor Multidimensi: ASVD, Bijeksi Cholesky pada SVD-LLM, serta Hambatan Spektral Dekomposisi Tucker dan Tensor Train

Faktorisasi peringkat rendah menggantikan matriks $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ dengan sepasang matriks padat berperingkat lebih kecil, menghasilkan percepatan yang tidak bergantung pada perangkat keras pada GPU/CPU mana pun sekaligus kompresi KV-cache operasional (hingga 50% tanpa kehilangan akurasi pada metode ASVD melalui penyempitan dimensi kanal key dan value). Namun, metode-metode awal seperti FWSVD dan ASVD (yang menormalisasi kanal menggunakan matriks diagonal amplitudo rata-rata $S_0$) tidak menetapkan korespondensi yang ketat antara besaran nilai singular yang dibuang dan galat rekonstruksi aktual keluaran lapisan $\|W X - W' X\|_F$, sehingga ketika rasio kompresi LLaMA-7B dinaikkan dari 30% menjadi 40%, perpleksitas ASVD pada WikiText-2 melonjak sekitar 28 kali lipat, melampaui 1407.

Algoritme **SVD-LLM** (Wang, Zheng, Wan, dan Zhang, ICLR 2025) menyelesaikan masalah ini melalui pemutihan data sadar-pemotongan (truncation-aware data whitening). Sepanjang aliran kalibrasi, matriks Gram $X X^\top$ diakumulasikan secara inkremental (tanpa menyimpan aktivasi itu sendiri di dalam memori) dan dengan syarat matriks tersebut definit positif, dekomposisi Cholesky $S S^\top = X X^\top$ dihitung, yang menjamin ortonormalitas aktivasi yang telah diputihkan $(S^{-1} X)(S^{-1} X)^\top = I$. Dengan melakukan SVD atas hasil kali $W S = U \Sigma V^\top$ dan membentuk matriks terpotong berperingkat $m$ sebagai $W' = U_m \Sigma_m V_m^\top S^{-1}$, para penulis membuktikan teorema bijeksi langsung dari rugi (Teorema 3.2 dan Akibat 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$Dengan demikian, pemotongan nilai-nilai singular terkecil $\sigma_i$ dari matriks $W S$ secara analitik meminimalkan rugi Frobenius kompresi lapisan pada data kalibrasi, sementara proses pemutihan dan pemotongan LLaMA-7B sendiri hanya memakan waktu sekitar 15 menit pada satu akselerator A100 dibandingkan ~5.5 jam pada ASVD. Pada rasio kompresi tinggi (≥40%), SVD-LLM mengkompensasi galat yang terakumulasi dengan pembaruan bentuk-tertutup (closed-form) secara berurutan pada faktor kiri $U'$ berdasarkan aktivasi masukan aktual $X'$ dari lapisan-lapisan sebelumnya yang sudah dikompresi (lihat Listing C.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$Pada LLaMA-7B (WikiText-2), pipeline lengkap SVD-LLM* menjaga perpleksitas pada tingkat 7.73 pada kompresi parameter 20%, 9.27 pada 40%, dan 15.00 pada 60% (dibandingkan 7.94, 13.73, dan 66.62 tanpa pembaruan $U'$, serta dibandingkan 18.94 pada LLM-Pruner dan 16.39 pada SliceGPT pada kompresi 40%; lihat panel tengah Lampiran A.4). Metode penerusnya, **SVD-LLM V2** (NAACL 2025) dan **HiSVD** (ACL 2026), mengatasi kegagalan numerik dekomposisi Cholesky pada matriks singular/degenerasi $X X^\top$ dan mengganti peringkat seragam dengan distribusi heterogen rasio kompresi antar lapisan, menurunkan perpleksitas LLaMA-7B menjadi 7.14 (20%), 8.87 (40%), dan 14.25 (60%) dengan percepatan throughput aktual pada SVD-LLM V2 hingga 2.71× pada A100. Di Prancis, kombinasi serupa antara SVD peringkat rendah dari matriks embedding $E \approx E_1 E_2$ dengan distilasi fitur dan penggabungan berpasangan berbobot atas lapisan dekoder (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ dikembangkan oleh Sy, Cerisara, dan Illina (laboratorium LORIA / CNRS, Nancy, 2026) untuk mengompresi transformer Whisper pada bahasa bersumber daya rendah Bambara (32 jam data audio-teks dengan alih kode yang sering): model menjadi 48% lebih ringkas dan 2.15× lebih cepat pada MacBook Air M1 dengan tetap mempertahankan setidaknya 90% kualitas aslinya.

Generalisasi SVD matriks ke struktur multidimensi atensi multikepala (MHA) dan pool pakar MoE diwujudkan melalui dekomposisi tensor — **format Tucker** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ dan **Tensor Train (TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, yang antara lain bertumpu pada karya-karya fundamental mazhab matematika Rusia (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). Metode TRAWL dan TensorLLM (IJCNN 2025) menunjukkan bahwa representasi bobot kepala atensi suatu lapisan dalam bentuk tensor 4D dan proyeksinya ke subruang Tucker bersama $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ bekerja sebagai peredam derau struktural yang mampu mengompresi MHA serta meningkatkan akurasi penalaran pada sejumlah benchmark tanpa pelatihan ulang (dan saat mengompresi tensor 4D dari KV-cache itu sendiri, dekomposisi Tucker secara konsisten menghasilkan galat rekonstruksi terkecil dibandingkan CP, t-SVD, dan TT pada Mistral dan LLaMA).

Di sisi lain, studi sistematis oleh Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov, dan Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) mengungkap hambatan teoretis fundamental bagi penerapan langsung dekomposisi tensor Frobenius tanpa pelatihan (HOSVD, TT-SVD, Tucker, TD-MoE) pada bobot LLM padat dan MoE. Optimasi norma Frobenius tidak selaras dengan pelestarian norma operator lapisan, dan pada spektrum berekor berat (heavy-tailed) dari transformer, hal ini mendistorsi subruang individual dari kepala atensi dan pakar, menyebabkan pergeseran geometri aliran residual (residual stream) yang terakumulasi seiring kedalaman serta merusak skalar tunggal yang sangat krusial — *bobot super* (super-weights pada lapisan awal `mlp.down_proj`). Pada LLaMA-2-7B, kompresi langsung terhadap enam lapisan tengah (16–21) dengan kombinasi Tucker+TT memperburuk perpleksitas C4 menjadi 12.45 (sebanding dengan penghapusan kasar seluruh blok), dan hanya penambahan tahap pemulihan LoRA peringkat 16 yang mengembalikannya ke 8.81.

| Kategori dan metode | Granularitas reduksi | Kebutuhan pelatihan ulang | Indikator utama kualitas dan percepatan |
| --- | --- | --- | --- |
| **SparseGPT** | Tidak terstruktur atau 2:4 (dengan kompensasi $H^{-1}$) | Tidak (128 segmen C4) | LLaMA-7B WikiText-2 PPL: 7.22 (50%), 10.94 (2:4); menurut evaluasi cloud Spheron, 2:4 mengompresi Llama 3.3 70B hingga 1×H100 |
| **Wanda / Wanda++** | Per baris `row, 1` tidak terstruktur atau 2:4 | Tidak (1 forward pass; pada Wanda++ — RO per blok) | Metrik 300× lebih cepat dari SparseGPT; LLaMA-7B PPL 7.26 (50%), LLaMA-2-70B zero-shot 67.03% (dibandingkan 67.08% model padat) |
| **OWL / Etaps** | Sparsitas tidak seragam dan ekstrem (70–90%) | Tidak (kalibrasi outlier / orde ke-2) | OWL menurunkan PPL Wanda pada LLaMA-7B (70%) dari 85.77 menjadi 24.55; Etaps pada LLaMA-2-7B menghasilkan PPL 10.99 (70%) dan 20.98 (90%) |
| **Lu et al. Expert Drop + Skip** | Penonaktifan $n-r$ pakar MoE + pelompatan dinamis berdasarkan ambang batas $\beta$ | Tidak (rekonstruksi pada kalibrasi) | Mixtral-8x7B-Instruct: penghapusan 2 pakar + skip memberi percepatan 1.27× (LM-eval 66.04); penghapusan 4 pakar — 1.33× |
| **MC-SMoE / REAM** | Penyelarasan permutasi neuron + penggabungan pakar berbobot | Tidak (penghitungan ulang berurutan pada REAM) | REAM (-25% pakar Qwen3/GLM4.5) mempertahankan akurasi asli; penggabungan 25% pada vLLM memperluas KV-cache sebesar 2.20× |
| **SVD-LLM / V2 / HiSVD** | Penggantian dua matriks peringkat rendah dengan pemutihan Cholesky | Tidak (pembaruan bentuk-tertutup $U'$; opsional LoRA) | LLaMA-7B WikiText-2 PPL pada kompresi 20% / 40% / 60%: 7.73 / 9.27 / 15.00 (SVD-LLM*) dan 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Faktorisasi multidimensi 4D MHA dan tumpukan pakar MoE 3D | Memerlukan perbaikan LoRA saat mengompresi sekelompok lapisan | Efektif untuk KV-cache 4D dan peredaman derau lokal MHA, tetapi tanpa perlindungan super-weights dan LoRA memicu pergeseran spektral |
## Bab 5. Interferensi Lintas-Operator: Interaksi antara Penyuntingan, Abiliterasi, Pelupaan, Pemangkasan, dan Kuantisasi

### 5.1. Pemisahan Subruang Keamanan dan Utilitas pada Pemangkasan dan Modifikasi Berperingkat Rendah (SNIP dan ActSVD)

Dalam skenario industri, penyuntingan, penyelarasan keamanan, pelupaan, dan kompresi diterapkan pada ruang bobot yang sama secara berurutan, sehingga menimbulkan interferensi timbal balik yang kuat. Geometri struktural dari perpotongan antara keamanan dan utilitas umum pada pemangkasan dan reduksi berperingkat rendah diteliti oleh Wei, Huang, Qi, Mittal, Wang, dan Henderson (Universitas Princeton, 2024).

Pada tingkat koneksi individual, para penulis mengevaluasi pentingnya parameter menggunakan kriteria Taylor orde pertama SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ secara terpisah pada himpunan kalibrasi keamanan $D_s$ dan himpunan utilitas $D_u$, dengan mengisolasi neuron keamanan melalui selisih teoretis-himpunan dari kuantil teratas $S(p, q) = S_s(q) \setminus S_u(p)$. Pada tingkat subruang linear, diperkenalkan dekomposisi berbobot aktivasi **ActSVD**, yang mengaproksimasi matriks keluaran $W X_{\text{in}} \approx U S V^\top$ dengan proyektor $\Pi = U U^\top$ ke vektor-vektor singular kiri utama. Dengan menotasikan $\Pi_u$ sebagai proyektor peringkat utama utilitas (berperingkat $R - r_u$), dan $\Pi_s$ sebagai proyektor peringkat utama keamanan (berperingkat $R - r_s$), komponen keamanan berperingkat rendah yang terisolasi diperoleh melalui proyeksi ortogonal:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ Analisis terhadap model Llama-2-7B-Chat dan Llama-2-13B-Chat menunjukkan kejarangan ekstrem pada sirkuit pelindung: neuron keamanan kritis yang terisolasi hanya mencakup sekitar **3% bobot**, sedangkan peringkat keamanan kritis hanya sekitar **2.5% dari total peringkat** matriks (kurang dari 100 dari 4096 peringkat, yang terutama terkonsentrasi di lapisan MLP). Penghapusan 3% neuron tersebut atau pengurangan koreksi berperingkat rendah $\hat{W} = W - \Delta W(r_u, r_s)$ meningkatkan tingkat keberhasilan serangan berbahaya (ASR) dari 0% menjadi lebih dari 90% sambil tetap mempertahankan utilitas umum model. Pada saat yang sama, ditemukan sifat kebalikan yang tidak sepele: *pemangkasan neuron dan peringkat dengan signifikansi terendah terhadap keamanan* justru meningkatkan ketahanan model terhadap dekode adversarial dengan menghilangkan jalur internal yang saling bersaing, sedangkan sekadar membekukan 3% bobot keamanan kritis yang ditemukan tidak melindungi dari serangan penyetelan halus (fine-tuning) berbiaya rendah, karena pengoptimal membangun lintasan memutar melalui sisa 97% parameter. Selain itu, penelitian mengenai kompresi yang adil (algoritma Debias-SparseGPT, EMNLP 2026) menunjukkan bahwa pemangkasan standar berbasis perpleksitas dapat memperkuat bias demografis dalam generasi apabila langkah kompensasi orde kedua pada SparseGPT tidak memperhitungkan divergensi diferensial aktivasi antar kelompok demografis.

### 5.2. Kegagalan Katastropik Pelupaan pada Kuantisasi 4-Bit dan Kebocoran Saluran Samping dari Masker Pemangkasan

Pelanggaran kritis terhadap komposisi operator ditemukan oleh Zhang dkk. (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) dan dianalisis secara mendetail melalui kurvatur Hessian dalam karya-karya tahun 2026. Ketika model menjalani pelupaan aproksimatif dengan batasan pelestarian utilitas (GA+GDR/KLR, NPO+GDR/KLR) dalam presisi penuh (FP16/BF16), lalu dikenai kuantisasi pasca-pelatihan 4-bit standar (GPTQ, AWQ, atau RTN), terjadi pemulihan spontan berskala besar atas data yang «dihapus»: secara rata-rata, proporsi pengetahuan terlupakan yang dipertahankan melonjak dari **21% pada presisi penuh menjadi 83% setelah kuantisasi 4-bit** (pada tolok ukur MUSE-News — dari ~13% menjadi ~54%, sedangkan memori verbatim `VerbMem` pada MUSE-Books untuk metode GAKLR — dari 13.0% menjadi 75.6% dan untuk NPOKLR — dari 12.4% menjadi 70.9%; lihat panel tengah Lampiran A.3), sementara kuantisasi 8-bit mempertahankan metrik pelupaan mendekati presisi penuh.

Efek ini ditimbulkan oleh kombinasi geometri diskrit kisi kuantisasi dan kurvatur tinggi pada lanskap rugi (lihat diagram di Lampiran B.2). Kuantisasi $N$-bit simetris memetakan blok bobot $w$ ke kisi seragam $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ dengan langkah $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, sehingga menimbulkan perturbasi deterministik $\Delta W = W_Q - W$. Sebagai contoh, pada amplitudo khas kelompok bobot $\|w\|_\infty = 0.06$, langkah kisi 4-bit ($2^3 - 1 = 7$) adalah $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (setengah lebar sel $\approx 4.29 \times 10^{-3}$), sedangkan langkah kisi 8-bit ($2^7 - 1 = 127$) adalah $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ — 18.1 kali lebih halus. Karena metode pelupaan menggunakan laju pembelajaran kecil demi menjaga utilitas, pergeseran bobot yang diinduksinya menjadi lebih kecil daripada setengah lebar kuanta 4-bit dan saat pembulatan runtuh kembali ke tingkat kuantum yang sama dengan bobot model awal sebelum pelupaan. Secara bersamaan, ekspansi Taylor orde kedua untuk rugi pelupaan di sekitar solusi $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ menunjukkan bahwa akibat kompromi dengan rugi retensi, solusi berhenti di lembah sempit dengan gradien tak-nol $\|g_f\|$ dan rasio informasi Fisher pelupaan terhadap retensi yang tinggi $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, sehingga membuat pelupaan hipersensitif terhadap galat pembulatan $\Delta W$. Untuk menekan kegagalan ini, kerangka kerja **SURE** menerapkan langkah pembelajaran yang ditingkatkan secara lokal hanya pada modul dengan signifikansi gradien maksimum (menurunkan `VerbMem` 4-bit pada MUSE-Books dari 75.6% menjadi 16.4% untuk GAKLR dan dari 70.9% menjadi 16.1% untuk NPOKLR), sementara metode **regularisasi sensitivitas kurvatur** menyisipkan derau pembulatan pada lebar bit target $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ ke dalam baris-baris dengan indeks $\rho_i$ tertinggi secara langsung selama proses pelupaan, menurunkan `VerbMem` 4-bit GAKLR hingga 6.2% dan menggeneralisasi secara stabil di antara skema AWQ dan GPTQ.

Vektor kedua pemulihan lintas-operator ditemukan pada metode *pelupaan berbasis pemangkasan* (Zhang dkk., CVPR 2026 — *Roots Beneath the Cut*). Jika penghapusan konsep dilakukan dengan mengenolkan bobot-bobot kritis secara persis, koordinat angka nol dalam matriks parameter akan mengungkap posisi koneksi yang dihapus. Dengan mengamati elemen-elemen yang tidak tersentuh pada himpunan $\Omega$, penyerang menyelesaikan masalah pelengkapan matriks berperingkat rendah dengan regularisasi norma nuklir (menggunakan metode IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ Retensi tanda dari elemen-elemen yang dipulihkan dengan amplitudo terbesar (Top-K Sign Retention) merekonstruksi pola aktivasi dominan dan membangkitkan kembali konsep yang dihapus. Perlindungan yang andal diberikan oleh **obfuskasi Gaussian** (Gaussian Obfuscation): alih-alih menuliskan angka nol, bobot yang dihapus diisi dengan sampel dari distribusi normal terpusat $\mathcal{N}(0, \sigma_M^2)$ yang disesuaikan dengan variansi bobot yang tidak dimodifikasi $\mathcal{N}(0, \sigma_U^2)$ sedemikian rupa sehingga probabilitas posterior untuk mendeteksi sel yang dimodifikasi pada sembarang interval $[-w, w]$ tidak menonjol dari latar belakang, sehingga memblokir lokalisasi masker $\Omega$ sambil sepenuhnya mempertahankan efek pelupaan.

### 5.3. Formalisme Terpadu «Skalpel dan Kuas» serta Regulasi Komposisi Operator Pasca-Pelatihan

Formulasi matematis terpadu untuk penyuntingan bobot tepat titik («kuas» / brush), pemangkasan neural struktural («skalpel» / scalpel), dan penghapusan seluruh lapisan transformer yang diikuti perbaikan jarang dirumuskan oleh Koltsov, Ignatenko, Surkov, dkk. (November 2026) dalam bentuk perturbasi jarang $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ dengan kendali norma-$L_0$ $\|\Delta\|_0$. Dalam mode «kuas», pengubahan paling banyak 0.0084% parameter (≤131 072 bobot pada kolom-kolom `down_proj`) meningkatkan macro-F1 klasifikasi emosi berkali-kali lipat (dari 0.100 menjadi 0.396–0.451 pada himpunan uji), sedangkan pada penyelesaian simbolik persamaan diferensial, peningkatan BLEU serupa sebesar 24–32% dijelaskan oleh penyelarasan notasi LaTeX, yang menegaskan pentingnya verifikasi suntingan berdasarkan kebenaran semantik dan bukan sekadar n-gram permukaan. Dalam mode «skalpel» ($\Delta = -W$ pada baris-baris $W_{\text{gate}}, W_{\text{up}}$), terungkap ketidaktunggalan fundamental dari masker pemangkasan optimal: dua masker independen yang menghapus 12.5–15% neuron MLP dengan indeks tumpang tindih Jaccard hanya **0.00125** (hanya 86 neuron yang sama dari 250 880 — satu menjarangkan terutama lapisan awal, yang lain lapisan dalam) mempertahankan tingkat kebenaran penyelesaian persamaan yang sama tingginya (84–86% dibandingkan 88% model dasar), sementara kalibrasi lapis-demi-lapis pada respons milik model sendiri dengan memperhitungkan pertumbuhan sepuluh kali lipat norma aktivasi sepanjang kedalaman melampaui perhitungan global standar Wanda sebesar 26 poin persentase (70% dibandingkan 44% pada masker 20%). Dipadukan dengan algoritma pemangkasan satu-lintasan sadar-kuantisasi gabungan (QOP, yang menyatukan pemilihan pendukung jarang dan kalibrasi tingkat terkuantisasi ke dalam satu optimasi lapis-demi-lapis), sintesis dari penelitian-penelitian yang dikaji menetapkan urutan lima tahap yang ketat untuk penerapan operator pasca-pelatihan saat menyiapkan model industri:

- **Konsolidasi arsitektural dan reduksi berperingkat rendah (REAM / SVD-LLM V2 / HiSVD)**: dijalankan pertama kali dalam presisi bit penuh, karena penggabungan pakar MoE dan faktorisasi matriks mengubah dimensi representasi tersembunyi serta statistik kovarians seluruh lapisan berikutnya.
- **Pelupaan terkendali dengan perataan kurvatur dan perlindungan perute (SimNPO atau SRMU + GRIP + SAM / regularisasi rasio Fisher)**: dilakukan sebelum finalisasi kuantisasi; untuk model MoE wajib menerapkan batasan nol per-pakar GRIP terhadap serangan Expert Forcing, sedangkan pada target penerapan INT4 dilakukan injeksi derau pembulatan pada baris-baris sensitif $\rho_i$.
- **Bedah perilaku aliran residual (MPOA Abliteration atau perbaikan dua tingkat RASA)**: ekstraksi vektor penolakan yang telah dibersihkan dari rerata tak-berbahaya sambil mempertahankan norma-$L_2$ per baris (atau perbaikan pakar keamanan kritis dengan perute dibekukan) dijalankan pada geometri lapisan yang sudah stabil tanpa mengganggu skala sebelum RMSNorm.
- **Penyuntingan fakta inkremental di ruang nol (AlphaEdit / MoEEdit / MoTE)**: proyektor $P = \hat{U}\hat{U}^\top$ dihitung berdasarkan kovarians kunci dari topologi final dengan pemeriksaan wajib atas ketiadaan lapisan non-linear `post_feedforward_layernorm` antara keluaran MLP dan aliran residual.
- **Pemangkasan semi-terstruktur 2:4 gabungan, kuantisasi berbobot perute, dan obfuskasi Gaussian pada masker pelindung (QOP / Wanda 2:4 + MoE-GPTQ)**: menyelesaikan pengemasan perangkat keras bobot; jika pemangkasan diterapkan untuk menghapus konsep sensitif, posisi nol pada masker diisi dengan derau terkalibrasi $\mathcal{N}(0, \sigma_M^2)$ untuk memblokir pelengkapan matriks.

## Lampiran A. Grafik dan Panel Empiris Komparatif

### A.1. Skalabilitas Penyuntingan Bobot Berurutan dan Ambang Batas Keruntuhan Katastropik

Panel empiris gabungan pertama membandingkan lintasan kumulatif metode proyeksi AlphaEdit pada LLaMA-3-8B saat penulisan aliran berurutan hingga 5000 suntingan kontrafaktual dengan hasil penyuntingan batch serentak atas 10 000 fakta zsRE pada GPT-J (6B) serta ambang batas keruntuhan katastropik metode generasi pertama pada pemasukan berurutan satu per satu.

Perbandingan ketiga panel mengungkap perbedaan struktural antara *keterpecahan batch serentak* dan *stabilitas aliran kumulatif*. Dalam mode batch serentak (panel tengah), matriks Gram $K_1 K_1^\top$ dari seluruh 10 000 fakta yang disunting diketahui secara bersamaan, sehingga inversi $(C_0 + K_1 K_1^\top)^{-1}$ pada MEMIT saling mengortogonalisasi kunci-kunci baru dan mempertahankan spesifisitas (26.6%) sangat dekat dengan GPT-J yang tidak dimodifikasi (27.0%). Saat beralih ke pemasukan berurutan seiring waktu (panel bawah dan atas), setiap langkah baru secara membabi buta menggeser bobot lapisan relatif terhadap keadaan sebelumnya. Proyektor ruang nol $P$ pada AlphaEdit menghilangkan kerusakan pengetahuan dasar $K_0$ pada rentang 2000 suntingan, namun penurunan metrik hingga ~49% pada titik 5000 suntingan menunjukkan bahwa akumulasi matriks suntingan historis $K_p K_p^\top P$ di dalam penyebut secara bertahap menghabiskan derajat kebebasan tersisa dari subruang $\text{colsp}(\hat{U})$ dan memerlukan distilasi berkala atau penyusunan ulang basis kovarians.

### A.2. Abliterasi Neuron Keamanan dan Pintasan Perutean pada Model Mixture of Experts (MoE)

Panel empiris kedua menggabungkan data kuantitatif mengenai pemaskeran lapis-demi-lapis neuron keamanan dengan metode GateBreaker pada delapan arsitektur MoE terbuka serta hasil uji kausal pemulihan perutean paksa (Routing Restoration) pada model OLMoE.

Distribusi peningkatan ASR antara 50% dan 100% lapisan yang diproses pada panel atas mengungkap dua eselon lokalisasi keamanan yang berbeda di antara keluarga MoE. Pada model generasi pertama dengan penyelarasan percakapan (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), sebagian besar efek pelindung terkonsentrasi pada paruh pertama dekoder: pada Qwen1.5-MoE, pemaskeran 2.4% neuron di 50% lapisan pertama langsung menaikkan ASR dari 5.1% menjadi 54.0%, sedangkan penambahan paruh kedua lapisan hanya menambah 3.8 poin persentase. Sebaliknya, pada model-model terbaru dengan pasca-pelatihan multi-tahap yang diperkuat (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), lapisan-lapisan dalam membawa penghalang penolakan kompensatoris yang berdiri sendiri, yang menggandakan atau melipattigakan ASR hanya ketika pemaskeran dilakukan secara menyeluruh di seluruh kedalaman jaringan.

### A.3. Mode Pelupaan Terkendali: Keterbelitan Domain, Kembalinya Pengetahuan pada Kuantisasi 4-Bit, dan Batasan Perute GRIP

Panel ketiga merangkum profil kuantitatif dari tiga permasalahan utama pelupaan mesin pada Bab 3 dan 5: penghapusan selektif pengetahuan berbahaya dalam mode satu-domain yang sangat terbelit pada Zephyr-7B, pemulihan memori verbatim buku MUSE-Books pada kuantisasi 4-bit, dan perbandingan batasan geometris perute MoE pada WMDP-Cyber.

Panel bawah menyoroti keseimbangan geometris yang halus dalam struktur batasan perute MoE. Jika seluruh baris perute diproyeksikan ke dalam satu «Ruang Nol Penuh» dari semua token yang dipertahankan pada lapisan tanpa pemisahan menurut pakar yang aktif, perute kehilangan fleksibilitas yang diperlukan pada kueri yang harus dilupakan, dan akurasi residual pada data berbahaya memburuk dari 0.26 menjadi 0.38. Pemecahan kovarians per-pakar $C_{j,\ell}$ dalam GRIP membebaskan arah ortogonal bagi setiap pakar secara terpisah, sehingga memungkinkan tercapainya secara bersamaan akurasi minimum pada himpunan yang dilupakan (0.24) dan pelestarian tinggi atas pengetahuan yang dipertahankan (0.65) dengan biaya waktu 1.71× dari eksekusi dasar (atau hanya 1.21× pada varian koreksi analitik perute pasca-pelatihan satu-langkah, yang memberikan stabilitas perutean 0.99).

### A.4. Efektivitas Pemangkasan Ekstrem, Reduksi SVD Berperingkat Rendah, dan Penonaktifan Pakar MoE

Panel empiris keempat membandingkan tiga keluarga metode kompresi parameter dari Bab 4: pelestarian akurasi zero-shot LLaMA-2-7B pada pemangkasan tak-terstruktur ekstrem 70–90%, dinamika perpleksitas WikiText-2 pada faktorisasi berperingkat rendah LLaMA-7B sebesar 20–60%, serta rasio akurasi LM-eval terhadap percepatan nyata saat penonaktifan dan pelompatan dinamis pakar pada Mixtral-8x7B-Instruct.

Data pada panel atas dan tengah menetapkan batas yang jelas bagi keberlakuan heuristik satu-lintasan tanpa perhitungan ulang bobot. Pada kompresi moderat (20%), pemutihan Cholesky saja sudah menghasilkan perpleksitas 7.94, hampir tidak dapat dibedakan dari varian dengan pembaruan faktor lapis-demi-lapis (7.73). Namun, pada penghapusan 60% parameter, ketidakselarasan aktivasi antarlapisan meningkat secara eksponensial seperti longsoran: pembaruan bentuk-tertutup berurutan atas matriks $U'$ menurunkan perpleksitas WikiText-2 lebih dari empat kali lipat (dari 66.62 menjadi 15.00, dan pada korpus C4 — dari 471.83 menjadi 26.26), persis seperti pada kejarangan 70–80% di mana penyertaan korelasi antarbobot orde kedua dalam Elsa dan Etaps mencegah keruntuhan kriteria satu-lintasan Wanda.

## Lampiran B. Diagram Arsitektur Mekanisme Intervensi pada Bobot dan Perutean

### B.1. Arsitektur Terpadu Bedah Aliran Residual dan Perute pada Transformer MoE

Diagram arsitektur pertama menyatukan pada tingkat satu blok dekoder transformer MoE jarang (yang mencakup jalur tak-bersyarat pakar bersama dan gerbang terkendali pakar yang dirutekan) titik-titik penerapan spasial dari keempat keluarga operator pasca-pelatihan.

Pemisahan topologis pada skema tersebut menjelaskan mengapa perlindungan atau modifikasi pada hanya satu simpul blok MoE menjadi tidak lengkap. Manipulasi pada bobot perute pusat semata membiarkan parameter internal pakar yang dirutekan (yang rentan terhadap akses langsung dalam kotak putih) maupun jalur tak-bersyarat kiri milik pakar bersama tetap tidak tersentuh. Secara simetris, penyuntingan lokal atau kompresi matriks pakar tanpa pengendalian perturbasi keluaran di penjumlah aliran residual mengubah distribusi vektor pada masukan perute lapisan berikutnya, sehingga memicu peralihan berantai pada pakar yang aktif ke arah bawah jaringan.

### B.2. Geometri Lanskap Rugi pada Pelupaan dan Kembalinya Pengetahuan di Kisi Kuantisasi 4-Bit

Diagram kedua mengilustrasikan sifat geometris konflik antara pelupaan mesin aproksimatif dan kuantisasi 4-bit yang kasar, dengan membandingkan minimum tajam pada pelupaan berbasis gradien standar terhadap dataran rata (plateau) yang diperhalus pada perataan kurvatur dan langkah besar yang terlokalisasi.

Skema tersebut menunjukkan landasan geometris yang menyatukan ketahanan pelupaan baik terhadap kompresi pasca-pelatihan maupun terhadap penyetelan halus adversarial (Relearning). Selama penghalang pelupaan masih berupa punggungan sempit di dalam satu sel kuantisasi 4-bit, setiap perturbasi parameter yang kecil — baik pergeseran pembulatan deterministik $\Delta W = W_Q - W$ maupun langkah gradien penyerang berdasarkan beberapa contoh — mengembalikan sistem ke cekungan penarik memori awal. Kombinasi antara pemindahan bobot yang terlokalisasi secara modular keluar dari batas sel kuantisasi (SURE) dan penekanan kurvatur Hessian di sepanjang arah Fisher yang sensitif membentuk dataran rata yang lebar dan invarian terhadap diskretisasi kisi.
## Lampiran C. Daftar Program Algoritma Referensi

Modul perangkat lunak di bawah ini diimplementasikan dalam Python menggunakan pustaka PyTorch dan SciPy sesuai secara tepat dengan rumus analitik pada Bab 1–4.

### Daftar Program C.1. Penyuntingan Bobot di Ruang Nol (AlphaEdit) dan Pembaruan Tensor Tucker — Woodbury untuk Lapisan MoE (MoTE)

Modul ini mengimplementasikan konstruksi proyektor idempoten simetris $P = \hat{U}\hat{U}^\top$ dari matriks kovariansi tak terpusat kunci yang dipertahankan $K_0 K_0^\top$, pembaruan aliran bentuk tertutup AlphaEdit untuk lapisan MLP padat, dan pembaruan terstruktur tensor MoTE pada manifold Tucker dengan proyeksi nol per-pakar serta reduksi Woodbury berukuran $T \times T$ untuk kumpulan pakar MoE.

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
    Menghitung proyektor ortogonal P = U_hat @ U_hat.T ke ruang nol kiri
    dari matriks kunci yang dipertahankan K0 berdasarkan kovariansi tak terpusat C0 = K0 @ K0.T.
    Dimensi: cov_k0 -> (d_in, d_in). Mengembalikan P -> (d_in, d_in).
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
    Pembaruan bobot bentuk tertutup AlphaEdit untuk penyuntingan berurutan.
    w_down: (d_out, d_in) — matriks MLP down_proj saat ini
    k1:     (d_in, n_edits) — kunci dari batch fakta baru
    v1:     (d_out, n_edits) — vektor nilai target dari batch baru
    proj_null: (d_in, d_in) — proyektor ke ruang nol K0
    kp:     (d_in, n_prev) | None — akumulasi kunci dari batch suntingan sebelumnya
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
    Penyuntingan terstruktur tensor untuk lapisan mixture-of-experts (MoTE)
    dengan proyeksi ruang nol per-pakar dan reduksi Woodbury T x T.
    expert_weights: (E, d_out, d_in) — tumpukan matriks down_proj dari seluruh E pakar
    gate_weights:   (T, E) — bobot router Top-K untuk T fakta yang disunting
    expert_keys:    (T, E, d_in) — kunci pakar pasca-gerbang
    target_values:  (d_out, T) — vektor keluaran target dari lapisan MoE
    expert_null_projectors: (E, d_in, d_in) — proyektor P_j (P_j @ K_{0,j} = 0)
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

    # 1. Ekstraksi matriks faktor HOSVD sepanjang tiga mode tumpukan bobot pakar
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Penghitungan residu campuran pakar saat ini di subruang U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Vektor desain terkompresi yang diproyeksikan nol c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Reduksi Woodbury bentuk tertutup berukuran T x T untuk inti Tucker G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Rekonstruksi pembaruan per-pakar dengan perkalian kanan terhadap P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Daftar Program C.2. Abliterasi Hibrida Pakar dan Router MoE (RASET + MPOA + SteerMoE)

Modul ini mengimplementasikan penghitungan kontrastif skor sensitivitas keamanan pakar $S_{l,i}$ (RASET), winsorisasi simetris pada persentil 0.995, ortogonalisasi Gram — Schmidt terhadap arah rata-rata tak berbahaya, renormalisasi per baris matriks `down_proj` hanya pada pakar keamanan terpilih (MPOA), serta pengendalian dinamis logit router pada tahap inferensi (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Pemangkasan simetris outlier aktivasi ekstrem (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Mengekstrak vektor satuan penolakan r_hat yang dibersihkan dari komponen
    rata-rata tak berbahaya (Projected Abliteration).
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
    Abliterasi ortogonal matriks penulisan dengan mempertahankan norma L2 baris (MPOA).
    w_out: (d_model, d_in) — matriks W_O atau expert.down_proj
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
    Menemukan pakar keamanan berdasarkan massa kontrastif router (RASET)
    dan menerapkan MPOA hanya pada matriks down_proj milik mereka.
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
    Pengendalian router tanpa pelatihan selama inferensi (SteerMoE):
    mengecualikan pakar yang dinonaktifkan dari Top-K dengan menggeser logit di bawah nilai minimum.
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

### Daftar Program C.3. Pelupaan Terkendali SimNPO, Pengalihan Selektif Representasi (SRMU), dan Perlindungan Geometris Router (GRIP)

Modul ini mengimplementasikan fungsi kerugian SimNPO dengan normalisasi panjang respons tanpa model referensi, pengalihan selektif representasi SRMU dengan peta kepentingan fitur logaritmik, serta konstruksi proyektor ruang nol per-pakar GRIP untuk router MoE.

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
    Kerugian pelupaan SimNPO tanpa model referensi dengan normalisasi terhadap panjang respons.
    logits:         (B, T, V) — logit keluaran model pada batch yang dilupakan D_f
    labels:         (B, T) — token target (-100 pada posisi prompt/padding)
    attention_mask: (B, T) — masker token valid dalam urutan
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
    Pengalihan selektif representasi (SRMU) untuk domain yang terbelit.
    direction_vec: vektor diskret V dari {-1, +1}^d.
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
    Membangun proyektor ruang nol per-pakar GRIP untuk baris router MoE
    berdasarkan kovariansi representasi yang dipertahankan yang memilih pakar j sebelum pelupaan.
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
    """Memproyeksikan gradien setiap baris router ke ruang nol GRIP yang diizinkan."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Daftar Program C.4. Pemangkasan Semi-Terstruktur 2:4 (Wanda), Pemutihan Cholesky dengan Pembaruan Bentuk Tertutup (SVD-LLM), dan Penggabungan Pakar (REAM)

Modul ini mengimplementasikan pembentukan masker semi-terstruktur 2:4 satu lintasan dengan metode Wanda, kompresi berorientasi pemotongan pada lapisan linear melalui dekomposisi Cholesky dengan penghitungan ulang bentuk tertutup yang tepat untuk faktor kiri $U'$ berdasarkan matriks Gram yang terganggu (SVD-LLM), serta penyelarasan permutasi neuron Hungaria pada penggabungan berbobot pakar MoE (REAM).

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
    Pemangkasan semi-terstruktur 2:4 satu lintasan dengan metode Wanda (row, 1).
    weight:            (d_out, d_in), dengan d_in merupakan kelipatan 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("Dimensi masukan d_in harus merupakan kelipatan 4 untuk masker 2:4.")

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
    Dekomposisi SVD-LLM berorientasi pemotongan dengan pemutihan Cholesky
    dan pembaruan bentuk tertutup faktor kiri U' pada kompresi tinggi (>=40%).
    Mengembalikan pasangan matriks berperingkat rendah (W_u, W_v), sedemikian sehingga W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Dekomposisi Cholesky S @ S.T = X @ X.T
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

    # 2. SVD dari matriks yang diputihkan W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Pembaruan bentuk tertutup U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Penyelarasan permutasi neuron tersembunyi FFN berdasarkan matriks
    biaya gabungan C_act + C_wt (REAM) dan penggabungan dua pakar yang dibobot berdasarkan arti penting.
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
## Lampiran D. Kompendium Terminologi dan Ilmiah Multibahasa (Bahasa Resmi PBB, Bahasa Jepang, dan Bahasa Portugis)

Korpus penelitian modern mengenai bedah bobot pasca-pelatihan pada LLM berkembang secara polisentris: di samping karya-karya berbahasa Inggris dari konferensi internasional terkemuka (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), di berbagai terbitan berkala akademik nasional dan repositori disertasi telah terbentuk sistem terminologi yang mapan serta prioritas ilmiah yang terspesialisasi. Tabel di bawah ini merangkum terminologi ilmiah yang tepat dalam enam bahasa resmi PBB, serta bahasa Jepang dan bahasa Portugis.

| Konsep / Operator | Русский (Rusia) | English | 中文 (Mandarin) | Français (Prancis) | Español (Spanyol) | العربية (Arab) | 日本語 (Jepang) | Português (Portugis) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Penyuntingan pengetahuan / bobot** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Abliterasi dan penghapusan konsep** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Pelupaan mesin terkendali** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Campuran pakar dan perute** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Pemangkasan / pruning (penjarangan bobot)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Reduksi peringkat rendah dan tensor** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

Analisis komparatif terhadap tradisi ilmiah regional menunjukkan tingkat komplementaritas yang tinggi dari kontribusi mereka terhadap teori umum bedah ruang bobot. Mazhab berbahasa Rusia dan Rusia (MSU, MIPT, Skoltech, INM RAS, ISP RAS, HSE University, UrFU, Innopolis University / BRAIn Lab, NPK «Kryptonite»), dengan bertumpu pada perangkat klasik dekomposisi peringkat rendah dan tensor (termasuk Tensor Train), pada tahun 2025–2026 menghadirkan percepatan enam kali lipat dalam penyuntingan model MoE pada manifold Tucker (MoTE), memformalkan hambatan spektral dan sensitivitas bobot super (*super-weights*) dalam kompresi tensor Frobenius pada LLM, menurunkan lebar bit efektif kuantisasi MoE hingga 2.8 bit melalui pembobotan Hessian dengan koefisien perute, serta mengembangkan pelupaan hipersferis klaster biometrik melalui minimisasi kesamaan kosinus intraklaster dan protokol komparatif *unlearning* SimNPO dalam format KnowEdit. Mazhab Tiongkok (Universitas Tsinghua, Universitas Zhejiang; jurnal 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) berfokus pada ko-optimasi sistem-perangkat keras untuk arsitektur MoE berskala sangat besar (orkestrasi *offloading* bobot pakar, penyeimbangan perutean, dan memori dekat CXL), penyuntingan batas pengetahuan berperingkat rendah secara selektif (RoseLoRA), taksonomi komprehensif atas risiko privasi dan *jailbreak*, serta kontrol akses yang dapat dibalik (*reversible*) terhadap kompetensi LLM melalui pelemahan neuron spesifik tugas dengan pembangkitan faktor otorisasi (Model-Guard).

Mazhab Roman Eropa dan mazhab berbahasa Portugis disatukan oleh keterkaitan erat antara algoritma kompresi dan pelupaan dengan rezim hukum perlindungan data (GDPR di UE dan LGPD di Brasil) serta inferensi lokal yang hemat energi. Pusat-pusat berbahasa Prancis (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) mengembangkan kerangka normatif-teknis *désapprentissage machine*, diagnostik mekanistik atas kontribusi nyata kepala atensi ke aliran residual untuk mendeteksi injeksi *prompt*, serta kompresi dekoder untuk bahasa bersumber daya rendah dengan alih kode (*code-switching*) melalui penggabungan lapisan berpasangan (*fusion de couches*) dan SVD penyematan (*embedding*). Kelompok-kelompok berbahasa Spanyol (UPC BarcelonaTech, Universitas Cádiz, CONICET, SEPLN) meneliti batas Pareto pemangkasan struktural MLP dalam kondisi keterbatasan memori yang ketat, optimasi evolusioner pada jalur kompilator mesin inferensi LLM terkuantisasi untuk menurunkan konsumsi energi, serta estimasi diferensial kebocoran distribusi token pada pelupaan berbasis aspek. Peneliti berbahasa Portugis di Brasil (USP, PUCRS, UERJ, komunitas SBC), dengan bertolak dari ketentuan *direito ao esquecimento* dalam LGPD, mendemonstrasikan selektivitas tinggi dari kombinasi SimNPO dengan LoRA dan penghentian dini Pareto, serta merumuskan kriteria proyeksi untuk pemangkasan struktural MHA dan MLP yang mengurangi jejak karbon dan konsumsi energi LLM sebesar 20% sambil mempertahankan penalaran *zero-shot*.

Pusat-pusat ilmiah berbahasa Arab dan Jepang mengungkap batas-batas struktural-linguistik yang kritis pada metode-metode yang awalnya dikalibrasi secara eksklusif pada korpus berbahasa Inggris. Peneliti di QCRI (Doha), MBZUAI (Abu Dhabi), dan komunitas ArabicNLP menemukan kegagalan transfer lintas bahasa pada penyuntingan parametrik ROME dan MEMIT antara bahasa Inggris dan bahasa Arab yang kaya secara morfologis akibat anisotropi representasi laten, menunjukkan ketidaklengkapan transfer sirkuit pertahanan penolakan dari bahasa Arab standar ke dialek Arabizi yang dilatinisasi pada tolok ukur AraSafe, mengembangkan mekanisme pelestarian plastisitas untuk melindungi hasil pelupaan dari pelatihan ulang, serta memverifikasi algoritma SparseGPT, Wanda, dan GPTQ pada model berbahasa Arab ALLaM-7B. Sementara itu, kelompok-kelompok peneliti Jepang (Universitas Tokyo, Universitas Tohoku, NAIST, Tokyo Denki University; asosiasi JSAI dan ANLP) mengungkap sifat topologis graf dari lonjakan distorsi samping (*Ripple Effect*) saat menyunting pengetahuan di dekat simpul hub, memperketat metrik evaluasi lokalitas penyuntingan (*Tighter Locality*), membangun generalisasi kontinu dari *mixture of experts* dengan jumlah moda tak hingga ($\infty$-MoE), serta memformalkan jendela pengendalian lapis demi lapis bagi register pragmatik tuturan di dalam aliran residual.
