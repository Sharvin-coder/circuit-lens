# circuit-lens

A small, tested mechanistic-interpretability toolkit built on
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens):
**logit lens**, **activation patching** (residual stream and per-head), and
**induction-head scoring**, plus restrained publication-style figures.
Everything runs on CPU; the two case studies below reproduce well-known
GPT-2 small results end to end.

All numbers and figures in this README were produced by the scripts in
`case_studies/` on 2026-08-16 (torch 2.13.0+cpu, transformer_lens 3.7.2,
seed 0) and are stored, with full configs and runtimes, as JSON in
`results/`.

## Install

```powershell
git clone https://github.com/Sharvin-coder/circuit-lens.git
cd circuit-lens
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -e .
# tests
uv pip install --python .venv\Scripts\python.exe pytest
.venv\Scripts\python.exe -m pytest
```

The case studies download GPT-2 small (~500 MB) on first run via
HuggingFace. The test suite deliberately uses only a few-MB toy model
(`attn-only-2l`).

## Quickstart

```python
from transformer_lens import HookedTransformer
from circuit_lens import logit_lens, plot_logit_lens_trajectory

model = HookedTransformer.from_pretrained("gpt2")
res = logit_lens(model, "The Eiffel Tower is in the city of", target=" Paris")
print(res.top_tokens[-1][0])          # model's actual top-1 prediction
print(res.target_rank.tolist())       # rank of " Paris" at every layer
plot_logit_lens_trajectory(res, "results/figures/logit_lens_paris_gpt2.png")
```

Running exactly this (`case_studies/logit_lens_demo.py`) shows " Paris"
climbing from rank 22947 at the embeddings to rank 2 by layer 10 — and,
honestly: GPT-2 small's final answer to this prompt is " London", with
" Paris" staying at rank 2. The lens makes the guess's emergence visible
either way:

| decoded point | top-1 token | logit(" Paris") | rank(" Paris") |
|---|---|---:|---:|
| embeddings (`0_pre`) | ` destro` | 0.52 | 22947 |
| `5_pre` | ` the` | 10.35 | 768 |
| `9_pre` | ` Chicago` | 20.33 | 9 |
| `10_pre` | ` London` | 24.68 | 2 |
| final output | ` London` | 15.34 | 2 |

![Logit lens trajectory](results/figures/logit_lens_paris_gpt2.png)

## Case study 1: induction heads in GPT-2 small

`case_studies/induction_heads.py` feeds 20 sequences of 31 random tokens
repeated twice (63 tokens with BOS) and scores every head by its mean
attention on the *induction stripe*: from each second-half position `t`
back to `t - L + 1`, the token that followed the previous occurrence of
the current token.

Top 10 heads (seed 0):

| rank | head | induction score |
|---:|---|---:|
| 1 | L5H5 | 0.929 |
| 2 | L6H9 | 0.894 |
| 3 | L7H10 | 0.893 |
| 4 | L5H1 | 0.890 |
| 5 | L7H2 | 0.801 |
| 6 | L10H7 | 0.561 |
| 7 | L10H1 | 0.546 |
| 8 | L9H6 | 0.543 |
| 9 | L9H9 | 0.495 |
| 10 | L5H0 | 0.493 |

The five clear winners — L5H5, L6H9, L7H10, L5H1, L7H2 — are exactly the
induction heads commonly reported for GPT-2 small in the literature.

![Induction head scores](results/figures/induction_heads_gpt2.png)

## Case study 2: IOI activation patching

`case_studies/ioi_patching.py` uses 8 Indirect-Object-Identification
prompt pairs of the form

> clean: "When **Mary** and **John** went to the store, **John** gave a drink to" → " Mary"
> corrupted: "When **Mary** and **John** went to the store, **Mary** gave a drink to"

and patches clean activations into the corrupted run, reporting the
recovered logit difference (answer − wrong name) as a fraction of
(clean − corrupted).

Measured on this run: clean logit diff **+3.815**, corrupted **−3.638**.

**Per-head z patching** (each head's attention output patched at all
positions), top 10 by recovered fraction:

| rank | head | recovery | role in Wang et al. (2022) |
|---:|---|---:|---|
| 1 | L8H6 | 0.323 | S-inhibition |
| 2 | L5H5 | 0.308 | induction |
| 3 | L8H10 | 0.292 | S-inhibition |
| 4 | L9H9 | 0.261 | **name mover** |
| 5 | L7H9 | 0.217 | S-inhibition |
| 6 | L3H0 | 0.160 | duplicate token |
| 7 | L7H3 | 0.131 | S-inhibition |
| 8 | L6H9 | 0.124 | induction |
| 9 | L10H0 | 0.117 | **name mover** |
| 10 | L10H10 | 0.080 | (backup name mover) |

The two most *negative* heads are L10H7 (−0.541) and L11H10 (−0.293) —
exactly the two "negative name mover" heads of Wang et al. Every head in
the top 10 belongs to their published IOI circuit. Two honest notes:
(i) with this symmetric name-swap corruption, patching a *whole* head's z
output credits the S-inhibition and duplicate-token/induction heads
(which read the repeated-name signal at the S2 position) as much as the
name movers themselves, so name movers do not top the table; L9H9 is
still the strongest late-layer positive head. (ii) L9H6, a name mover in
the paper, scores ≈0 here (−0.009) — isolating it requires
position-specific or path patching, which this toolkit does not do.

![IOI per-head patching](results/figures/ioi_head_patching_gpt2.png)

**Residual-stream patching** (layer × position) shows the classic
information flow: patching the second "John" (S2) position recovers
≈100% of behavior at layers 0–4 (still 0.71 at layer 8), then the effect
jumps to the final " to" position from layer 9 on (0.95 at layer 9, 0.99
at layer 11) — the handoff from subject-tracking to name-moving.

![IOI residual-stream patching](results/figures/ioi_resid_patching_gpt2.png)

## How activation patching works

Let $x_{clean}$ and $x_{corr}$ be a minimal pair of prompts and let the
metric be the logit difference at the final position,
$\Delta(x) = \mathrm{logit}(t_{ans}) - \mathrm{logit}(t_{wrong})$.
Run the model on $x_{clean}$ and cache every activation. Then re-run it on
$x_{corr}$, but overwrite one chosen activation $a$ (a residual-stream
vector at one layer and position, or one head's $z$ output) with its
cached clean value, giving $\Delta_{patched}(a)$. The reported score is

$$\mathrm{recovery}(a) \;=\; \frac{\Delta_{patched}(a) - \Delta(x_{corr})}{\Delta(x_{clean}) - \Delta(x_{corr})}$$

which is 0 if the patch changes nothing and 1 if restoring that single
activation restores the entire clean behavior. Because only one
activation is swapped between two otherwise-identical forward passes, a
high score is *causal* evidence that the information distinguishing clean
from corrupted flows through that component.

## Package layout

| module | contents |
|---|---|
| `circuit_lens/logit_lens.py` | per-layer decoding of the residual stream through the final LN + unembedding |
| `circuit_lens/patching.py` | residual-stream (layer × position) and attention-head-z (layer × head) patching |
| `circuit_lens/induction.py` | induction-stripe scoring of every head on repeated random sequences |
| `circuit_lens/viz.py` | heatmaps + trajectory plots (RdBu_r for signed values, Blues for scores, 200 dpi PNG) |
| `case_studies/` | the three runnable scripts behind every number above |
| `tests/` | 22 pytest tests, GPT-2 not required |

## Limitations

- **Single template, small n.** The IOI study uses one sentence template
  and 8 name pairs (the original paper uses many templates and hundreds of
  prompts), so recovery fractions carry sampling noise; head *identities*
  are stable but third decimals are not meaningful.
- **Noising direction only.** We patch clean → corrupted. Denoising and
  path patching (needed to separate name movers from backup heads) are not
  implemented.
- **Full-sequence head patching.** Per-head patches replace z at *all*
  positions, which is standard for a first pass but coarser than
  position-specific head patching.
- **CPU-scale.** Sweeps are sequential forward passes; fine for GPT-2
  small, slow for anything much larger.
- **Logit-lens caveat.** The logit lens describes what the residual stream
  *would* decode to; intermediate layers are not trained for this readout,
  so early-layer decodings are suggestive, not causal claims (see the
  tuned-lens literature).

## References

- Elhage et al. (2021), *A Mathematical Framework for Transformer
  Circuits*. Anthropic. https://transformer-circuits.pub/2021/framework/index.html
- Wang et al. (2022), *Interpretability in the Wild: a Circuit for
  Indirect Object Identification in GPT-2 small*. arXiv:2211.00593.
- nostalgebraist (2020), *interpreting GPT: the logit lens*.
  https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Olsson et al. (2022), *In-context Learning and Induction Heads*.
  https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html

## License

MIT — see [LICENSE](LICENSE).
