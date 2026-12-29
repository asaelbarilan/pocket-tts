# How RenikudPlus's teacher was trained, and which corpus the student needs

**NO CODE CHANGED.** Written 2026-12-29 from the ReNikud paper (arXiv 2606.20179, Melichov,
Kolani & Alper) and the Hugging Face repos. Companion to `distillation-architectures.md`.

## The headline

ReNikud is **not** a from-scratch model. It is `dicta-il/dictabert-large-char` with three
per-character classification heads. What bought its accuracy is the corpus: **1.52M sentences
of Hebrew text aligned character-by-character to IPA, derived from ~1.7K hours of Vox Knesset
audio**. Their ablations price the data source at ~8 WER points and the architecture choice at
~8 more.

## Their pipeline

1. Vox Knesset, ~1.7K hours, unlabeled, re-segmented to 5-15 s clips.
2. Two ASR passes per clip: orthographic (`ivrit-ai/whisper-large-v3-turbo`) and IPA (the same
   Whisper, fine-tuned first on Phonikud pseudo-labels over SASpeech ~18 h and
   `ivrit-ai/crowd-recital` ~50 h, then on ILSpeech ~2 h of gold IPA; 2.4% CER on ILSpeech test).
3. An FST aligns the unvocalized characters to the IPA string, giving each character a
   (consonant, vowel, stress) triplet. Handles geresh digraphs, word-final ח as /aχ/, and
   silent matres lectionis as a null consonant.
4. Filter on ASR word-count agreement, successful alignment and length outliers. Mismatched
   samples are *split*, not dropped: 474K samples become **1.52M**, keeping ~60% of words.

Heads: consonant 25 classes, vowel 5 + null + /aχ/, stress binary. Constrained decoding
(per-letter consonant mask, exactly one stress per word) is worth 0.6 WER.
**The paper gives no optimizer, learning rate, batch size, step count or hardware.**

## The two ablations that should decide the build

Architecture, same data (test WER/CER): ByT5 seq2seq 32.1/11.0 · CTC on DictaBERT 27.9/8.9 ·
encoder-decoder 27.0/7.6 · per-char heads unconstrained 24.9/7.1 · **per-char constrained
24.3/6.6**.

Data source, same architecture (test WER/CER): gold ILSpeech only 40.8/12.8 · Phonikud text
corpus 32.6/11.0 · Knesset Vox with Phonikud text labels 33.0/9.9 · **Knesset Vox with
audio-derived labels 24.3/6.6**. Two hours of expert gold IPA is the *worst* option.

## Their low-data transfer result, which is our situation

Reusing the pre-trained ReNikud encoder with a nikud head, fine-tuned on Knesset sentences
labeled through the Dicta Nakdan API, evaluated on 100 corrected Nakdimon sentences:

    sentences   ReNikud init   DictaBERT init
    1,000          23.6%          37.4%
    10,000         13.4%          15.7%

At 1,000 sentences the initialization is worth 14 WER points. That is exactly the scale our
teacher dump runs at.

## What this changes for the student

**Our 12,010 transcripts are 0.8% of what the teacher saw.** The train-vs-valid reading
(+0.756 against +0.737) says the student is not memorising *this* corpus; it does not say the
student has seen enough Hebrew. Re-test the capacity claim on a real corpus before buying a
bigger student on the strength of it.

The corpus to use is public and Knesset-domain, the same domain as our TTS data:
`Phonikud/phonikud-phonemes-data` (CC) —

    voxknesset-whisper-abjad-he-ipa.tsv   123 MB   parallel Hebrew <-> IPA, the ReNikud signal
    knesset_phonemes_v2.txt.7z            237 MB   Knesset text with phonemes
    hedc4-phonemes_v1.txt.7z              227 MB   HeDC4 web corpus, wider domain
    13k_manual.tsv                        2.8 MB   manually corrected -- eval only, never train

Consequences:

- Stage 1 should dump the teacher over this text, not over our manifests. At 599 chars/s and
  27 kB per character the dump is the binding cost, which is the argument for caching the
  mixed vector rather than 13 dense layers before scaling up.
- **Stage 3 needs no teacher pass**: the consonant/vowel/stress labels are already in that
  corpus as IPA. Align them per character as the paper does and train the three heads on real
  labels, keeping the per-letter constraint structure.
- Hold out a manual eval slice in the style of their Nakdimon 100.

## One discrepancy, not smoothed over

The paper's vowel head has 5 vowels + null + /aχ/. The shipped ONNX emits
`vowel_logits [B, T, 6]` over ∅ a e i o u, with no /aχ/, beside `consonant_logits [B, T, 25]`
and `stress_logits [B, T, 2]`. **RenikudPlus is not the paper's ReNikud.** Its model card
scores 86.2 OVERALL against ReNikud's 78.2, and on the **Gender** category **99.3 against
59.9** — the category this project exists for, and independent confirmation that the cue lives
in this checkpoint. The card names no training data, so its recipe is not public.

## Sources

- ReNikud: Audio-Supervised Hebrew Grapheme-to-Phoneme Conversion — https://arxiv.org/abs/2606.20179
- Phonikud — https://arxiv.org/abs/2506.12311 · https://github.com/thewh1teagle/phonikud
- https://huggingface.co/datasets/Phonikud/phonikud-phonemes-data
- https://huggingface.co/datasets/Phonikud/ILSpeech
- https://huggingface.co/notmax123/RenikudPlus
