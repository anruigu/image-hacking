# image-hacking

How does the result of maximising a frozen cat/dog classifier's dog score in pixel space
change with the number of training images? Experiment run 2026-12-20.

The write-up is `post/index.html` (open it in a browser). Short version: the highest-scoring
picture is nonsense at every training set size from 8 to 50,000 images. More data makes the
nonsense cheaper to reach (the pixel change needed falls roughly as N^-0.21) and makes it
shared between networks trained on different pictures.

## Files

- `prep_data.py`: downloads CINIC-10 and saves its cats and dogs (54,000 images at 32x32) to `data/catdog.npz`.
- `lib.py`: data split (4,000 held out, 50,000 pool in three disjoint thirds), models (small CNN, MLP), training recipe.
- `train.py arch seed N...`: trains one network per size into `runs/`. `sweep.sh` trains all 74.
- `evalall.py`: gradient ascent on the dog score from real cats and blank canvases, then judging by
  sibling networks, the 50,000-image networks and CLIP. Writes `runs/eval.json` and `runs/eval_gallery.npz`.
- `clipjudge.py`: zero-shot CLIP as an outside judge (needs `transformers`).
- `build_post.py`, `post_template.html`, `svgchart.py`, `gallery.py`: build the write-up and contact sheets in `figs/`.
- `runs/`: results and training logs. The trained networks (300 MB) and the dataset are not in the repo;
  `prep_data.py` and `sweep.sh` recreate them in a few hours on 16 CPU cores.

Needs `torch`, `numpy`, `datasets`, `pillow`, and `transformers` for the CLIP judge.
