# FLICKD: AI Outfit Detection & Matching System

An end-to-end smart tagging pipeline for detecting, localizing, and matching fashion items from short-form video reels using YOLOv8, CLIP, and FAISS.

## Quick Start

Needs Python 3.10 or newer. The first run downloads about 1 GB of models.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python setup_demo.py              # sample catalog (1,400 products) and a sample video
python build_index.py             # takes a few minutes on a CPU
python -m src.process_video --video-path data/videos/demo.mp4
```

To use an NVIDIA GPU, install the CUDA build of PyTorch from
[pytorch.org](https://pytorch.org/get-started/locally/). It is picked up automatically.

### API

```bash
python run_api.py                 # then open http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `POST /process-video` | Tag a video already on this machine: `{"video_id": "demo", "video_path": "data/videos/demo.mp4"}` |
| `POST /build-index` | Build or rebuild the index from a catalog CSV |
| `GET /health` | Check that the models and index are loaded |

The API has no login and reads any file path it is given, so it only listens on this machine.
Add authentication and restrict the paths before changing `api.host`.

### Your own data

- **Catalog:** put `catalog.csv` in `data/catalog/`, then run `python build_index.py --force-rebuild`.
  Columns: `product_id`, `image_url` (a URL, or a path relative to the CSV), and optionally
  `product_name` and `category`. See `data/catalog/catalog_template.csv`.
- **Categories:** use `top`, `bottom`, `dress`, `jacket`, `shoes`, `bag`, `hat` or `accessory`.
  Items are then only matched to products of the same kind, which improves results a lot.
- **Captions:** put the caption and hashtags in a `.txt` file named like the video.
- **Many videos:** `python process_dataset.py --dataset-dir <folder containing videos/>`

## How It Works

```mermaid
flowchart TD
    Video[Video Input] --> FrameExt[Frame Extraction]
    FrameExt --> YOLO[YOLOv8: people, bags, accessories]
    YOLO --> Garment[Clothing Detector: garments on each person]
    YOLO --> CLIPImg[Fashion CLIP Image Encoder]
    Garment --> CLIPImg
    CLIPImg --> Track[Tracking: group sightings of the same garment]
    Track --> FAISS[FAISS Search, same category only]
    Track --> Color[Zero-shot Color]
    FAISS --> Match[Best Match + Alternatives]

    Caption[Caption + Hashtags] --> CLIPTxt[Fashion CLIP Text Encoder]
    CLIPTxt --> Vibe[Zero-shot Vibe Classification]

    Match --> Output[JSON Output]
    Color --> Output
    Vibe --> Output
```

1. **Frame extraction**: OpenCV samples the video at 6 frames per second to follow people, and looks for
   garments in 1 frame per second.
2. **Detection**: YOLOv8 finds people, bags, ties and umbrellas. A clothing detector then finds the
   tops, bottoms, dresses, jackets, shoes, hats and bags on each person.
3. **Tracking**: sightings of the same garment are grouped by who wears it, how it looks (a
   512-dimensional CLIP embedding) and its color.
4. **Matching**: FAISS compares each garment's average embedding with the catalog and returns the 5
   closest products by cosine similarity: exact (0.9 and up), similar (0.6 to 0.9), or dropped.
5. **Color**: the same embedding is compared with 15 color names.
6. **Vibes**: the caption and hashtags are compared with 7 vibes (Coquette, Clean Girl, Cottagecore,
   Streetcore, Y2K, Boho, Party Glam). Plain or unrelated captions get no vibe.
7. **Output**: each garment gives one product, and each product is listed once.

Thresholds and models are set in `config/config.yaml`.

## Output Format

```json
{
  "video_id": "abc123",
  "vibes": ["Coquette", "Y2K"],
  "products": [
    {
      "type": "dress",
      "color": "black",
      "match_type": "similar",
      "matched_product_id": "prod_456",
      "confidence": 0.84,
      "product_name": "Black Summer Dress",
      "alternatives": [
        {
          "match_type": "similar",
          "matched_product_id": "prod_789",
          "confidence": 0.79,
          "product_name": "Black Midi Dress"
        }
      ]
    }
  ]
}
```

## Limitations

- Matching and tracking were tuned on one sample video. Check the thresholds on your own catalog.
- Vibes were exactly right for 17 of 20 made-up test captions. They have not been tested on real ones.
- Colors agreed with the sample catalog's labels about 70% of the time (300 products).
- Small, blurry or half-hidden items are often missed or mismatched.
- A garment may still be listed twice if its wearer leaves and comes back looking different.

## Tests

```bash
pytest -m "not models"            # seconds, no downloads
pytest                            # also runs the real models
```

## Tech Stack

- **YOLOv8** (ultralytics): people and accessory detection
- **[fashion-object-detection](https://huggingface.co/yainage90/fashion-object-detection)** (transformers): garment detection
- **[Marqo-FashionCLIP](https://huggingface.co/Marqo/marqo-fashionCLIP)** (open-clip-torch): image and text embeddings
- **FAISS**: vector similarity search
- **FastAPI**: REST API
- **OpenCV**: video processing

## License

This project's own code is under the [MIT License](LICENSE). It depends on Ultralytics YOLOv8, which is
AGPL-3.0: distributing the app or offering it as a service brings AGPL obligations unless you buy an
Ultralytics license.

`setup_demo.py` downloads a video from [Intel's sample videos](https://github.com/intel-iot-devkit/sample-videos)
(CC BY 4.0) and photos from a [product dataset](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
that states no license. Use the photos for local testing only.

## Author

Built for FLICKD AI Hackathon - IIT Delhi Startup

