# Data Sources and Attribution

## Team 8 Parallel Corpus

- Languages: English, Baras, and Caramoran.
- Total aligned records: 1,500.
- Original source language: Baras.
- English translations: Prepared from Baras by Team 8 members.
- Caramoran translations: Provided by classmates and friends.
- Translation review: Conducted by Team 8 members.
- Collection period: Approximately October 2026.
- Exact collection dates: Not recorded here.
- Contributor permission: Obtained in writing, as confirmed by the group.
- Sharing permission: Confirmed by the group.
- Privacy: The group confirmed that the corpus contains no
  identifying personal information.

The written permission records should be retained privately.

## Dataset Distribution

- Original corpus: 1,500 aligned records.
- Training: 1,050 records (70%).
- Validation: 225 records (15%).
- Testing: 225 records (15%).
- Augmented V3 training: 1,080 records.
- Augmented V4 training: 1,080 records.

V5 model training uses the V4 augmented training dataset.

## Tagalog Reference Corpus

Source: Tatoeba and its contributors.

Website: https://tatoeba.org/

Download source: https://tatoeba.org/en/downloads

License: Creative Commons Attribution 2.0 France.

https://creativecommons.org/licenses/by/2.0/fr/

A sample of 1,500 sentences was selected for vocabulary
comparison using random seed 42.

The Tagalog reference corpus was not used for model fine-tuning.

## Pre-trained Model

Model: facebook/nllb-200-distilled-600M

Source:
https://huggingface.co/facebook/nllb-200-distilled-600M

License: Creative Commons Attribution-NonCommercial 4.0.

https://creativecommons.org/licenses/by-nc/4.0/

Team 8 adapted this model using LoRA for academic,
noncommercial translation research.

The original base model weights are not included
directly in this Git repository.
