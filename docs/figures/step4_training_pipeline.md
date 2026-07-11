# Step 4: Training Pipeline Workflow

This diagram documents the actual control flow implemented in
`src/l1_gec/models/finetune_encoder_decoder.py::run_training`. It is a
description of the code as written, not a depiction of results — no model
has been trained yet (see `IMPLEMENTATION_STATUS.md`). Reused directly in
the technical report (Step 7) once real results exist to accompany it.

```mermaid
flowchart TD
    A["Load experiment config\n(finetune_t5.yaml)"] --> B["set_seed(training.seed)"]
    B --> C["create_experiment_dir()\n+ save_config_snapshot()"]
    C --> D["load_l1_profile()\n→ l1_code"]
    D --> E["FCECorpusLoader.load()\n(real corpus, user-supplied path)"]
    E --> F["split_records()\ntrain / val / test"]
    F --> G["Load T5 tokenizer + model\n(base_checkpoint from config)"]
    G --> H["tokenize_records()\nfor each split"]
    H --> I["build_training_arguments()\nfp16 auto-detected, all values from config"]
    I --> J["Seq2SeqTrainer.train()\nwith EarlyStoppingCallback"]
    J --> K["trainer.evaluate(test_dataset)"]
    K --> L["plot_training_curves()\n→ figures/loss_curve.png"]
    K --> M["save_metrics_summary()\n→ metrics_summary.json"]
    K --> N["_append_to_comparison_table()\n→ results/turkish_fce/baseline_comparison.csv"]
    J --> O["Save best checkpoint\n→ checkpoints/best/"]

    style A fill:#90EE90
    style B fill:#90EE90
    style C fill:#90EE90
    style D fill:#90EE90
    style F fill:#90EE90
    style N fill:#90EE90
    style E fill:#FFD580
    style G fill:#FFD580
    style H fill:#FFD580
    style I fill:#FFD580
    style J fill:#FFD580
    style K fill:#FFD580
    style L fill:#FFD580
    style M fill:#FFD580
    style O fill:#FFD580
```

**Legend:** Green = executed and verified in the development sandbox (config
loading, seeding, experiment-folder creation, data splitting, comparison-table
writing — all torch-free logic). Orange = implemented but requires
torch/transformers, which could not be installed in the development sandbox
(no network access) — see `scripts/verify_training_pipeline.py` for the
smoke test that exercises this entire orange path quickly before a full run.

## Experiment Directory Layout (produced by a real run)

```
experiments/finetune_t5_turkish_fce_<timestamp>/
├── config_snapshot.yaml       # exact config used, for reproducibility
├── metrics_summary.json       # final test-set metrics
├── checkpoints/
│   └── best/                  # best model + tokenizer, by eval_loss
└── figures/
    └── loss_curve.png         # train/val loss over training
```
