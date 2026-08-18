# RECOVER

This repository is the official implementation of RECOVER.

<p align="center">
  <img src="RECOVER/docs/RECOVER.png" width="900"/>
</p>

## Abstract

How do we classify nodes accurately on heterophilic graphs when training labels are infected by neighbors' majority classes? In many real-world applications, annotators lack sufficient evidence for each node in isolation and thus rely on its neighborhood context, causing labels to drift toward the neighborhood majority. We call this bias structural label infection, a graph-dependent corruption that makes supervision appear artificially homophilic even though the underlying graph remains heterophilic. This setting is particularly challenging because message passing quickly reinforces infected labels, making corrupted nodes look confident and rendering common loss- or agreement-based denoising methods unreliable.

Structural label infection affects both hop selection and label correction. Because corrupted labels are aligned with neighborhood majorities, optimizing hop weights with these labels gives fake-homophilic neighborhoods an artificial advantage. This is especially harmful on heterophilic graphs, where useful propagation is not restricted to immediate neighbors. Moreover, prediction is produced by a model trained on infected labels, so directly copying it as a new label can pass the same infection to the next training round.

We propose Recover (Robust nodE Classification under structural label nOise Via multi-score hop routing and prototypE Relabeling), a robust node classification framework that severs the feedback loop between infected supervision and structural propagation. Instead of allowing corrupted labels to dictate neighborhood aggregation, Recover secures robust representations by dynamically routing propagation through proxies based on static features and averaged task confidence. Subsequently, it directly rectifies the corrupted supervision by projecting these stabilized embeddings against reliable class prototypes. Extensive experiments demonstrate that Recover achieves up to 29.41 percentage-point improvement in accuracy under infected-label settings.

## Prerequisites

Our code was tested with Python `3.9.18` and the following packages:

- `numpy==2.0.2`
- `pandas==2.3.3`
- `scipy==1.13.1`
- `scikit-learn==1.6.1`
- `ruamel.yaml==0.19.1`
- `h5py==3.14.0`
- `torch==2.8.0`
- `torch-geometric==2.6.1`

To install the required packages:

```bash
cd RECOVER
pip install -r requirements.txt
```

## Datasets

This release currently includes the following five datasets.

| Dataset | #Nodes | #Edges | #Feat. | #Classes | Homophily |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 5,429 | 1,433 | 7 | 0.81 |
| Pubmed | 19,717 | 44,338 | 500 | 3 | 0.80 |
| BlogCatalog | 5,196 | 343,486 | 8,189 | 6 | 0.40 |
| Flickr | 7,575 | 239,738 | 12,047 | 9 | 0.24 |
| ACM-PSP | 3,025 | 1,098,778 | 1,902 | 3 | 0.64 |

Sources:

- Cora, Pubmed: <https://github.com/kimiyoung/planetoid>
- BlogCatalog, Flickr: <https://github.com/EdisonLeeeee/GraphData>
- ACM-PSP: <https://github.com/THUDM/HGB>


## Run

Run a single RECOVER experiment with `run_recover.py`.

```bash
cd RECOVER
python run_recover.py --dataset cora --noise_type random --noise_rate 0.3 --device cuda:0
```

```bash
cd RECOVER
python run_recover.py --dataset acm-psp --noise_type structure --noise_rate 0.3 --split_mode config --device cuda:0
```

Main files:

- `run_recover.py`: single-experiment entry point
- `predictor/recover_Predictor.py`: RECOVER training logic
- `predictor/module/TriViewGPRGNN.py`: tri-view routing backbone
- `utils/`: data loading, noise injection, and helper utilities

## Reference

If you use this code, please cite the following paper.

```bibtex
@inproceedings{yoon2026recover,
  author    = {Hoyoung Yoon, Junghun Kim and U Kang},
  title     = {Robust Node Classification under Structural Label Noise via Multi-Score Hop Routing and Prototype Relabeling},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26)},
  year      = {2026}
}
```

- First author: Hoyoung Yoon (crazy8597@snu.ac.kr)
- Second author: Junghun Kim (bandalg97@snu.ac.kr)
- Corresponding author: U Kang (ukang@snu.ac.kr)
