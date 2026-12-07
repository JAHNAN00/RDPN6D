# Full LM13 trial: original real + synthetic training splits and estimated test boxes.
_base_ = ["../gdrn/lm/a6_cPnP_lm13.py"]

OUTPUT_DIR = "output/local_epoch1/lm13"
SEED = 42
DATALOADER = dict(NUM_WORKERS=2)
SOLVER = dict(
    IMS_PER_BATCH=8,
    TOTAL_EPOCHS=1,
    CHECKPOINT_BY_EPOCH=True,
    CHECKPOINT_PERIOD=1,
    AMP=dict(ENABLED=False),
)
TRAIN = dict(PRINT_FREQ=50)
