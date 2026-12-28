# Third-party notices

## ggml (MIT)

The i-quant lattice tables in `Sources/BasaltCore/GGUF/GGUFGrids+IQ1.swift`, `GGUFGrids+IQ2.swift` and `GGUFGrids+IQ3.swift`, and the block layouts that `GGUFDequant` and `GGUFMetalSource` decode, come from `ggml/src/ggml-common.h` of https://github.com/ggml-org/llama.cpp.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## TensorFold TFP6 reference vectors (Apache-2.0)

The test inputs and expected values in [Fixtures/golden/TFP6](Tests/BasaltTests/Fixtures/golden/TFP6) come unmodified from [ashhart/TFQ at b937a2ff](https://github.com/ashhart/TFQ/tree/b937a2ffdd98130b28501203f6a86dd2aec7dec5/spec/tfp6_vectors). The [Apache License 2.0](Tests/BasaltTests/Fixtures/golden/TFP6/LICENSE) accompanies the vectors.
