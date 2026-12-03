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

**What basalt supports.** Appendix C (`Приложение В` / `Приложение C`) of each monograph maps its mechanisms to `basalt`: supported, partial, not yet, or out of scope, with the file, flag, or issue for each. Problem-book checklists live in [#816](https://github.com/goodmai/basalt/issues/816) (Monograph 1) and [#1075](https://github.com/goodmai/basalt/issues/1075) (Monograph 2).

**License.** Text: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code listings in Appendix B: MIT, like the rest of the repository.
