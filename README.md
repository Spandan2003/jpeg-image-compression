# JPEG-Inspired Grayscale Image Compression

A **Python** image codec exploring block-DCT compression, quantization, Huffman coding and reconstruction.

The implementation uses OpenCV and NumPy. It converts color input to grayscale; it does not establish an RGB/YCbCr color codec or a standards-compatible JPEG bitstream. `jpeg2.py` adds custom byte serialization to the encoding/decoding pipeline.

## Compression pipeline

```mermaid
flowchart LR
    A[Input image] --> B[Grayscale and padding]
    B --> C[8 by 8 block DCT]
    C --> D[Quantization]
    D --> E[Zigzag and coefficient coding]
    E --> F[Huffman coding and custom bytes]
    F --> G[Decode and reconstruct]
```

The `quality` argument scales the quantization matrix. Reconstruction is lossy: changing that parameter changes the coefficient precision and should be evaluated against both reconstructed quality and serialized size.

## Files and demonstration

| File | Role |
|---|---|
| `JPEG_engine.py` | Huffman and coefficient reconstruction routines |
| `jpeg.py` | Earlier `JPEGCodec` variant |
| `jpeg2.py` | Codec variant with custom byte serialization |
| `test.ipynb` | Exploratory notebook |
| `images/`, `images2/` | Example images; source/licensing should be documented |

`jpeg2.py` imports `cv2`, `numpy` and `matplotlib`; no dependency manifest is provided. A proposed isolated environment needs those packages, with exact versions recorded after validation.

The current demonstration is at the bottom of `jpeg2.py`. It selects `images2\image6.png`, uses quality 50, writes `output/img6.bin` and opens a comparison plot. From the repository root on Windows, after reviewing those file writes and configuring dependencies, its existing entry point is:

```powershell
python jpeg2.py
```

The example runs at module import as well as direct invocation. It is not a side-effect-free library import, and its input path is platform dependent. The selected quality is supplied to both encoding and decoding rather than established here as a self-contained standard JPEG header.

## Results and limitations

A useful next experiment would compare serialized bytes and reconstruction error across fixed quality settings and attributed images, with original dimensions/cropping and aligned image sizes explicitly checked. The padding formula currently adds a block even for dimensions divisible by eight; assess its effect before presenting size comparisons.

Implemented by Spandan Anaokar. Preserve the existing MIT license and any required image attribution. [Repository](https://github.com/Spandan2003/jpeg-image-compression)
