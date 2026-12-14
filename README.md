# Manga reader files for きつね

The files the iPhone app downloads, once and only when asked, to read the text on manga pages. They are Core ML conversions of:

- `detector`: [comic-text-detector](https://github.com/dmMaze/comic-text-detector) by dmMaze, GPL-3.0 (see `LICENSE`).
- `encoder`, `decoder`, `vocab.txt`: [manga-ocr-base](https://huggingface.co/kha-white/manga-ocr-base) by Maciej Budyś, Apache-2.0 (see `LICENSE-manga-ocr`).

Changes: converted to Core ML at 16-bit precision, with the decoder rewritten to take four beams. `convert_manga_models.py` is the script that does it. The converted files are offered under the same licences as their sources.
