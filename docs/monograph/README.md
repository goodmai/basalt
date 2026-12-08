# Research monographs by Aleksei Boklag (Алексей Боклаг)

This directory contains chronological technical monographs accompanying `basalt`, pairing historical taxonomy and mathematical foundations with a live implementation matrix (`Appendix C` / `Приложение В`) mapped to `Sources/` and GitHub problem-book tracking issues.

## 1. Evolution of neural network architectures, mathematical mechanisms and training algorithms (1958–2027)

One chapter per year from the Mark I perceptron (1958) to the sparse hybrid, full-duplex speech and recurrent-depth diffusion models of 2026–2027, with a glossary of tensor notation, summary tables of architectures and benchmarks (Appendix A), twelve reference PyTorch listings (Appendix B), a table of what basalt already runs (Appendix C, tracked in issue [#816](https://github.com/goodmai/basalt/issues/816)) and a bibliography of 445 numbered sources.

| Language | File |
|---|---|
| Русский (original) | [evo.ru.md](evo.ru.md) |
| English | [evo.en.md](evo.en.md) |
| Français | [evo.fr.md](evo.fr.md) |
| Español | [evo.es.md](evo.es.md) |
| 中文 | [evo.zh.md](evo.zh.md) |
| العربية | [evo.ar.md](evo.ar.md) |

The Russian text is the original. The other five official UN languages are translations made with AI assistance; where they differ, the Russian version is authoritative. Formulas are images in [images/](images/), shared by all languages.

Also on the [website](https://bas-alt.vercel.app/monograph/) and on [Hugging Face](https://huggingface.co/datasets/goodmai/neural-network-evolution-1958-2027).

## 2. Chronological evolution of neural network fine-tuning methods (2018–2027)

Taxonomy, mathematical mechanisms, empirical benchmarks (Tables A1–A5), six verified reference Python listings across PyTorch, PEFT, TRL, DSPy, and Apple MLX (Appendix B), a 33-row `basalt` implementation matrix (Appendix C, tracked in problem-book issue [#1075](https://github.com/goodmai/basalt/issues/1075)), and 141 numbered sources covering ULMFiT through LoRA, QLoRA, DoRA, AdaLoRA, PiSSA, GaLore, DPO, GRPO, DAPO, ORPO, SimPO, NVFP4/MXFP4, QAD, WaveFT, PatchKV, and BetterTogether (DSPy + GEPA + RLVR).

| Language | File |
|---|---|
| Русский (original) | [finetune.ru.md](finetune.ru.md) |
| English | [finetune.en.md](finetune.en.md) |
| Français | [finetune.fr.md](finetune.fr.md) |
| Español | [finetune.es.md](finetune.es.md) |
| 中文 | [finetune.zh.md](finetune.zh.md) |
| العربية | [finetune.ar.md](finetune.ar.md) |

The Russian text is the original. The other five official UN languages are translations made with AI assistance; where they differ, the Russian version is authoritative.

Also on the [website](https://bas-alt.vercel.app/monograph/finetune/) and tracked in problem-book issue [#1075](https://github.com/goodmai/basalt/issues/1075).

## 3. Interpretability of machine learning via feature interactions and additive models (2006–2027)

Analytical monograph covering post-hoc XAI and glass-box IML from `RuleFit` and SHAP to `Faith-SHAP`, `k-SII`, `PolySHAP`, `OddSHAP`, `ProxySHAP`, `TN-SHAP`, EBM/NAM/`ORSF`/`ANOVA-TPNN`/`GAMformer`/`CALM`, generalized fANOVA (`Amari-ANOVA`, `DIP`), `PatternGAM` and Rashomon sets, computational complexity theorems ($\Sigma_2^P$-hardness), causal `do-Shapley`, domain extensions (`FIxLIP`, `TextGenSHAP`, `OrdShap`, `GraphSHAP-IQ`), and generative/alignment interpretability (`PC`/`CPC`, `CB-LLM`/`CB-AE`, `SARM`, `SHAP-RM`, and `Auto-Rubric` / Rubrics-as-Rewards), with a 28-row `basalt` implementation matrix (Appendix C, tracked in problem-book issue [#1175](https://github.com/goodmai/basalt/issues/1175)) and 74 numbered sources.

| Language | File |
|---|---|
| Русский (original) | [additive.ru.md](additive.ru.md) |
| English | [additive.en.md](additive.en.md) |
| Français | [additive.fr.md](additive.fr.md) |
| Español | [additive.es.md](additive.es.md) |
| 中文 | [additive.zh.md](additive.zh.md) |
| العربية | [additive.ar.md](additive.ar.md) |

The Russian text is the original. The other five official UN languages are translations made with AI assistance; where they differ, the Russian version is authoritative.

Tracked in problem-book issue [#1175](https://github.com/goodmai/basalt/issues/1175).

**Monograph 3 implementation status (`#1175`, Waves 11–15):**
- **21 / 28 live on `main` (Waves 11–14):** `Auto-Rubric` (`#1177`), `SARM` (`#1178`), `SHAP-RM` (`#1179`), `PolySHAP`/`OddSHAP`/`ProxySHAP` (`#1180`), Additive EBM KL & Causal PC (`#1181`), `TextGenSHAP`/CoT faithfulness (`#1192`), `FIxLIP` (`#1193`), Global importance & Data Shapley/Beta/Banzhaf (`#1194`), `CB-LLM`/`CB-AE`/`ConceptController` (`#1195`), interaction screening & `shapiq` indices (`#1196`), amortized/TN-SHAP & `Metagame` (`#1197`), generalized fANOVA & Rashomon sets (`#1198`), formal `CSR`/`MSR`/`do-Shapley` (`#1199`), `GNAN`/`GraphSHAP-IQ` (`#1200`), vision concepts `CBM`/`SOP` (`#1201`), and `OrdShap`/`SurvFD`/`SurvSHAP-IQ` (`#1202`).
- **28 / 28 with Wave 15 (`#1203`, `#1204`):** landing the remaining 7 tabular GAM rows (Section 2 of Appendix C: `mgcv`/`COSSO`/`SpAM`, `EBM`/`GA2M`, `NAM`/`NODE-GA2M`/`NBM`/`HONAM`, `Additive GP`/`LA-NAM`, `ORSF`/`ANOVA-TPNN`, `GAMformer`, and `CALM`) completes full **28 / 28** Monograph 3 parity; static Appendix C tables inside `additive.*.md` sync with `#1175` once `#1203`/`#1204` merge.

**Language parity roadmap (`#1215`):** All three monographs currently ship in the **6 official UN languages** (`ru`, `en`, `fr`, `es`, `zh`, `ar`). Planned monograph parity expands UN-6 with **`ja` (日本語), `id` (Bahasa Indonesia), and `sw` (Kiswahili)** to align with the repository README and `scripts/translate_docs.swift` locale roster.

**What basalt supports.** Appendix C (`Приложение В` / `Приложение C`) of each monograph maps its mechanisms to `basalt`: supported, partial, not yet, or out of scope, with the file, flag, or issue for each. Problem-book checklists live in [#816](https://github.com/goodmai/basalt/issues/816) (Monograph 1), [#1075](https://github.com/goodmai/basalt/issues/1075) (Monograph 2), and [#1175](https://github.com/goodmai/basalt/issues/1175) (Monograph 3).

**License.** Text: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code listings in Appendix B: MIT, like the rest of the repository.
