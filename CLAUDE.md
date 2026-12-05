# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this
repository.

## Project Overview

MicroGrowLinkService is a Gradio web application for predicting optimal growth media for
microorganisms based on their traits. It's part of the KG-Microbe project under KG-Hub and uses a
KOGUT model trained on the KG-Microbe knowledge graph.

Users select microbial traits (`FEATURE_CATEGORIES` in config.py, plus isolation source) and
receive ranked growth media with confidence levels and similar taxa. The UI can also fill traits
from an NCBITaxon or BacDive ID and assess a trait profile's information content.

## Architecture

The model runs in-process: `src/predict.py` loads the KOGUT checkpoint with PyTorch. Nothing calls
MicroGrowLink's environment or prediction script. A prediction runs `predict_media()` →
`initialize_predictor()` (when there is no predictor or Device changed; any `validate_paths()`
error stops here) → `build_feature_string()` → `validate_features()` (errors stop here) →
`MicroGrowPredictor.predict()` → `format_predictions_for_display()` → `find_similar_taxa()`.

### Component Responsibilities

- **app.py**: `create_interface()` builds the Gradio UI, including the trait dropdowns (each offers
  None, "unknown" and the valid values; default "unknown");
  `predict_media()`, `assess_trait_profile()` and `lookup_taxon()` are the handlers; `main()`
  launches the web server on port 7860.
- **config.py**: paths, valid trait values, thresholds, UI text, `validate_paths()`.
- **src/feature_utils.py**:
  - `build_feature_string()`: converts dropdown selections to "type:value" format
    - Skips None and "unknown" values (treats them as not selected)
    - Writes the four pathway groups as `pathways:<value>`
  - `parse_feature_string()`: parses feature strings into dictionaries
  - `validate_features()`: checks coverage against knowledge graph entities
  - `format_validation_message()`: creates user-friendly validation messages
- **src/predict.py**: `MicroGrowPredictor` loads vocabularies and model, ranks media, adds
  softmax/logit scores, confidence and DuckDB media labels; `quick_predict()` is a one-call helper.
- **src/models/**: `kogut_model.py` (`load_kogut_model()`), `feature_encoder.py`
  (`KOGUTFeatureEncoder`, scores, confidence levels).
- **src/similar_taxa.py**, **src/taxon_lookup.py**: DuckDB queries on the KG TSVs (similar taxa by
  Hamming distance; traits and media for a taxon ID).
- **src/assess.py**, **src/information_content_assessment.py**: trait-profile assessment.
- **src/ui_components.py**: advanced options, lookup and output components, `create_examples()`.

### External Dependencies

**Local files** (`data/` and `models/` are gitignored; `python setup.py` downloads them from
Google Drive):
- **Model file**: `models/kogut_20251026_212314.pt` (`config.MODEL_PATH`)
- **Vocabularies**: `data/kogut/vocabularies.json` - Entity and relation vocabularies from
  KG-Microbe
- **Isolation sources**: `data/isolation_source_hierarchy.json`, built by
  `scripts/build_isolation_source_hierarchy.py`

**MicroGrowLink directory** (sibling): the MicroGrowLink repository must be present at
`../MicroGrowLink/` relative to this service. `config.py` (`KG_NODES_FILE`, `KG_EDGES_FILE`),
`src/predict.py`, `src/similar_taxa.py`, `src/taxon_lookup.py` and the hierarchy script read
`merged-kg_nodes.tsv` and `merged-kg_edges.tsv` from `../MicroGrowLink/data/`. `setup.py`
extracts those TSVs into this repository's `data/` instead, where the app does not read them.
MicroGrowLink keeps nothing under `data/` in git, so a fresh clone lacks them: create
`../MicroGrowLink/data/` and copy or symlink `data/merged-kg_*.tsv` into it (see Installation).

### Feature Validation

Features are validated before prediction (thresholds in config.py):
- **Minimum 3 features recommended** (warns if less)
- **Minimum 2 categories recommended** (warns if less)
- **Minimum 50% coverage required** (errors if less)
- Coverage checked against `data/kogut/vocabularies.json` to ensure features exist in KG

Confidence levels (`add_confidence_annotations()` in src/models/feature_encoder.py; "features"
counts features found in the KG):
- **High**: ≥80% coverage, ≥5 features
- **Medium**: ≥60% coverage, ≥3 features
- **Low**: <60% coverage or <3 features

## Development Setup

### Prerequisites

- [uv](https://github.com/astral-sh/uv) package manager (recommended)
- Python 3.9+ (managed by uv via .python-version)
- `../MicroGrowLink/data/` holding the KG TSVs (see External Dependencies)

### Installation

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies (creates venv automatically)
uv sync

# Download model and data from Google Drive into models/ and data/ (asks to confirm, ~615 MB)
python setup.py

# The app reads the KG TSVs from ../MicroGrowLink/data/, not data/: link them there
mkdir -p ../MicroGrowLink/data && ln -s "$PWD"/data/merged-kg_*.tsv ../MicroGrowLink/data/

# Verify paths in config.py point to correct locations
uv run python -c "import config; print('\n'.join(config.validate_paths()) or 'Paths OK')"
```

`pyproject.toml` defines the dependencies (Gradio, pandas, DuckDB, PyTorch, NumPy, SciPy) and the
dev dependencies (pytest, black, ruff); `uv sync` installs them into one environment.
`.python-version` pins Python 3.11 for uv. `requirements.txt` is a legacy list kept for pip
when uv is not available; it is out of date (no torch, numpy or scipy).

### Running the Service

```bash
# Launch Gradio app with uv (or: uv run app.py)
uv run python app.py

# Access at http://localhost:7860
```

### Development Commands

```bash
# Test feature string building
uv run python -c "from src.feature_utils import *; print(build_feature_string(temp_opt='mid2', oxygen='aerobe'))"

# Test prediction (requires valid model/data)
uv run python -c "from src.predict import quick_predict; print(quick_predict('temp_opt:mid2,oxygen:aerobe'))"

# Add a new dependency / remove a dependency / update all dependencies
uv add <package-name>
uv remove <package-name>
uv sync --upgrade
```

## Key Implementation Notes

### Model Configuration and Caching

- The KOGUT model requires `hidden_dim=64`, set in `config.DEFAULT_HIDDEN_DIM = 64`;
  `MicroGrowPredictor` builds the model with it. The UI's Hidden Dimension field is passed to
  `predict()` but ignored, so a different model variant needs `config.DEFAULT_HIDDEN_DIM` changed.
- `app.py` keeps one global `predictor`, created on the first prediction and re-created only when
  the Device option changes.
- Each prediction still loads KG TSVs into a new in-memory DuckDB: `merged-kg_nodes.tsv` up to
  three times (`_get_labels()` from `predict()` and `format_predictions_for_display()`, then
  `get_labels()` from `format_similar_taxa_for_display()`) and `merged-kg_edges.tsv` once
  (`find_similar_taxa()`).

### Error Handling

- Configuration errors shown at startup but don't block app launch; any `validate_paths()` error
  blocks every prediction (`initialize_predictor()`)
- Feature validation errors displayed to user before prediction, which they block
- Prediction failures caught and displayed with helpful messages

### Extending Features

To add new feature categories:
1. Add to `FEATURE_CATEGORIES` in config.py
2. Create dropdown in `create_interface()` in app.py (`create_feature_inputs()` in
   ui_components.py is imported but unused and uses old category keys)
3. Add parameter to `build_feature_string()` in feature_utils.py
4. Add it to `predict_media()` and `assess_trait_profile()` in app.py, to their `.click()` inputs,
   and to `lookup_taxon()`'s return values and outputs
5. Update examples in `create_examples()` in ui_components.py and the `gr.Examples` inputs list
   in app.py

### Model Selection

Currently hardcoded to KOGUT: `MicroGrowPredictor` stores its `model_type` argument but never uses
it, and `config.MODEL_TYPE` only affects `validate_paths()` and the startup banner. To support
multiple models:
1. Add model_type radio button to UI
2. Update config.py with paths for each model
3. Pass model_type to MicroGrowPredictor
4. Load the matching model there: `MicroGrowPredictor.__init__` always calls `load_kogut_model()`
