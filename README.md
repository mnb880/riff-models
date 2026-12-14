# riff-models

Model files that the Riff app can download for optional features. Nothing here is code.

## bs-roformer-sw-4s.onnx: high-quality parts

Separates a song into six parts: bass, drums, other, vocals, guitar and piano.

- **Source:** the six-part BS-RoFormer "SW" checkpoint, as distributed by python-audio-separator (`BS-Roformer-SW.ckpt`, SHA-256 `24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e`). The architecture is BS-RoFormer (Lu et al., 2023, "Music Source Separation with Band-Split RoPE Transformer"). It was trained by its authors, not by this repo.
- **Changes:** converted to ONNX (opset 17) for 4-second pieces (345 STFT frames). The weights are stored as fp16. A few operations are rewritten as equivalent ones: Einsum, ReduceL2, Neg and GLU. The STFT and inverse STFT are not in the graph.
  - Input `spec`: (1, 345, 4100), the STFT of the piece (n_fft 2048, hop 512, Hann, centred, 44.1 kHz), real and imaginary parts per frequency and channel.
  - Output `masks`: (1, 6, 345, 4100), each part's complex mask in the same layout.
- **Licence:** CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/), the same as the original checkpoint. Non-commercial use only, with credit, and changed versions under the same licence.
