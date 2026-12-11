# Bounded end-to-end check: 16 real RGB-D frames, batch 2, 8 optimizer steps.
_base_ = ["../gdrn/lm/a6_cPnP_lm13.py"]

OUTPUT_DIR = "output/local_smoke/train"
SEED = 42
CUDNN_BENCHMARK = False
INPUT = dict(CHANGE_BG_PROB=0.0, COLOR_AUG_PROB=0.0)
DATALOADER = dict(NUM_WORKERS=0)
SOLVER = dict(
    IMS_PER_BATCH=2,
    TOTAL_EPOCHS=1,
    WARMUP_ITERS=0,
    CHECKPOINT_PERIOD=1,
    CHECKPOINT_BY_EPOCH=True,
    AMP=dict(ENABLED=False),
)
DATASETS = dict(
    TRAIN=("lm_local_ape_train",),
    TEST=("lm_local_ape_test",),
    DET_FILES_TEST=(),
)
DATA_CFG = dict(
    lm_local_ape_train="configs/local/lm_ape_train.json",
    lm_local_ape_test="configs/local/lm_ape_test.json",
)
MODEL = dict(
    LOAD_DETS_TEST=False,
    CDPN=dict(BACKBONE=dict(PRETRAINED=""), PNP_NET=dict(MASK_ATTENTION="mul")),
)
TEST = dict(TEST_BBOX_TYPE="gt", AMP_TEST=False)
VAL = dict(USE_BOP=False)
TRAIN = dict(PRINT_FREQ=1)
