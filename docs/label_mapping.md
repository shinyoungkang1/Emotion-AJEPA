# Label Mapping

## Decision

The benchmark will evaluate on a shared `core7` canonical set:

- `anger`
- `disgust`
- `fear`
- `joy`
- `neutral`
- `sadness`
- `surprise`

We will also preserve source-only auxiliary labels that do not map cleanly across datasets:

- `calm`
- `contempt`
- `excited`
- `frustrated`
- `non-face`
- `other`
- `unknown`

Every normalized sample should keep both:

- `source_label`
- `canonical_label_core7`

And, when needed:

- `auxiliary_label`

## Why `core7`

`core7` is the cleanest overlap across the datasets we actually plan to use first. It avoids forcing questionable merges such as:

- `calm` -> `neutral`
- `excited` -> `joy`
- `frustrated` -> `anger`
- `contempt` -> `disgust`

Those labels still matter, but they should be preserved as source-specific or auxiliary labels instead of treated as identical.

## Matrix

| Dataset | Source Label | Canonical Core7 | Auxiliary | Notes |
| --- | --- | --- | --- | --- |
| RAVDESS | neutral | neutral |  | direct |
| RAVDESS | calm |  | calm | keep source-only |
| RAVDESS | happy | joy |  | direct |
| RAVDESS | sad | sadness |  | direct |
| RAVDESS | angry | anger |  | direct |
| RAVDESS | fearful | fear |  | direct |
| RAVDESS | disgust | disgust |  | direct |
| RAVDESS | surprised | surprise |  | direct |
| MELD | anger | anger |  | direct |
| MELD | disgust | disgust |  | direct |
| MELD | fear | fear |  | direct |
| MELD | joy | joy |  | direct |
| MELD | neutral | neutral |  | direct |
| MELD | sadness | sadness |  | direct |
| MELD | surprise | surprise |  | direct |
| IEMOCAP | angry / anger | anger |  | direct |
| IEMOCAP | happy / happiness | joy |  | direct |
| IEMOCAP | sad / sadness | sadness |  | direct |
| IEMOCAP | neutral | neutral |  | direct |
| IEMOCAP | fear / fearful | fear |  | direct |
| IEMOCAP | surprise / surprised | surprise |  | direct |
| IEMOCAP | disgust | disgust |  | direct |
| IEMOCAP | excited |  | excited | keep separate |
| IEMOCAP | frustrated / frustration |  | frustrated | keep separate |
| IEMOCAP | other |  | other | catchall |
| AffectNet | neutral | neutral |  | direct |
| AffectNet | happy / happiness | joy |  | direct |
| AffectNet | sad / sadness | sadness |  | direct |
| AffectNet | surprise | surprise |  | direct |
| AffectNet | fear | fear |  | direct |
| AffectNet | disgust | disgust |  | direct |
| AffectNet | anger | anger |  | direct |
| AffectNet | contempt |  | contempt | keep separate |
| AffectNet | uncertain |  | unknown | exclude from core metrics |
| AffectNet | none |  | other | non-emotion bucket |
| AffectNet | non-face / noface |  | non-face | QA/filtering only |
| FER+ | neutral | neutral |  | direct |
| FER+ | happiness / happy | joy |  | direct |
| FER+ | surprise | surprise |  | direct |
| FER+ | sadness / sad | sadness |  | direct |
| FER+ | anger / angry | anger |  | direct |
| FER+ | disgust | disgust |  | direct |
| FER+ | fear | fear |  | direct |
| FER+ | contempt |  | contempt | keep separate |
| FER+ | unknown |  | unknown | exclude from core metrics |
| FER+ | non-face / no-face / noface |  | non-face | QA/filtering only |

## Evaluation Rule

For cross-dataset metrics:

- include only samples with a non-null `canonical_label_core7`
- preserve auxiliary labels for filtering, subgroup analysis, and UI review

For dataset-specific diagnostics:

- auxiliary labels may still be visualized and inspected
- but they should not be mixed into the shared `core7` benchmark by default

## Code

The concrete mapping lives in [backend/app/label_mapping.py](/home/shin/emotion/backend/app/label_mapping.py).
