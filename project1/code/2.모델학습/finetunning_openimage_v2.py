# finetunning_openimage.py  (robust path resolution, conservative finetuning)
import os, sys, time, logging, warnings, shutil, random, gc
from pathlib import Path
import numpy as np, yaml, torch
from ultralytics import YOLO

# safe loader for some torch versions
try:
    from torch.serialization import add_safe_globals
    import ultralytics.nn.tasks as ut
    add_safe_globals([ut.DetectionModel])
except Exception:
    pass

# ---------- logging ----------
ROOT = Path("/home/alpaco/jws")
ts = time.strftime("%Y%m%d_%H%M%S")
LOG_PATH = ROOT / f"train_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"),
              logging.StreamHandler(sys.__stdout__)]
)
logger = logging.getLogger("train")
def _warn_to_log(msg, cat, fn, ln, file=None, line=None):
    logging.warning(f"{cat.__name__}: {msg} ({fn}:{ln})")
warnings.showwarning = _warn_to_log
logging.info(f"Logging to {LOG_PATH}")

# ---------- paths / env ----------
PROJECT_DIR = ROOT / "runs_yolo8"
WEIGHT_DIR  = ROOT / "models_yolo8"
DATA_YAML   = ROOT / "coco_focus3.yaml"
TRAIN_LIST  = ROOT / "oi_focus3_train.txt"
VAL_LIST    = ROOT / "oi_focus3_val.txt"
OI_ROOT     = ROOT / "datasets" / "oi_focus3_yolo"  # produced by prepare_oi_focus3.py

PROJECT_DIR.mkdir(parents=True, exist_ok=True)
WEIGHT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS   = int(os.getenv("EPOCHS", 10))
IMGSZ    = int(os.getenv("IMGSZ", 640))
LR0      = float(os.getenv("LR0", "0.0001"))
COS_LR   = bool(int(os.getenv("COS_LR", "0")))
FOCUS_REPEAT = int(os.getenv("FOCUS_REPEAT", "1"))
WORKERS_GPU  = int(os.getenv("WORKERS_GPU", "2"))
CPU_BATCH    = int(os.getenv("CPU_BATCH", "8"))
FT_MODE      = os.getenv("FT_MODE", "head_only")  # head_only | cls_only_mask
RUN_ID       = os.getenv("RUN_ID") or ts

MODELS = ["yolo12n.pt"]

BATCH_DEFAULT = int(os.getenv("BATCH", "32"))
BATCH_MAP = {"yolo12n.pt": int(os.getenv("BATCH_12N", BATCH_DEFAULT))}
def batch_for(name): return BATCH_MAP.get(name, BATCH_DEFAULT)

TARGET_CLS = (39, 41, 67)  # COCO indices

COCO_NAMES = [
 "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
 "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
 "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
 "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
 "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
 "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
 "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
 "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

# ---------- utils ----------
def fix_seed(seed=777):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return "out of memory" in s or isinstance(e, torch.cuda.OutOfMemoryError)

def clear_cuda():
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

def _list_images(d: Path):
    exts = {".jpg",".jpeg",".png",".bmp",".webp"}
    return sorted(str(p) for p in d.rglob("*") if p.suffix.lower() in exts)

def _resolve_split_dir(root: Path, split: str) -> Path:
    # support both export layouts:
    # 1) <root>/images/<split>
    # 2) <root>/data/images/<split>
    cands = [root/"images"/split, root/"data"/"images"/split]
    for d in cands:
        if d.exists() and any(d.iterdir()):
            return d
    raise AssertionError(f"OI {split} 이미지 폴더를 찾지 못함: {cands}")

def _ensure_lists_and_yaml():
    tr_dir = _resolve_split_dir(OI_ROOT, "train")
    va_dir = _resolve_split_dir(OI_ROOT, "val")

    tr_imgs = _list_images(tr_dir)
    va_imgs = _list_images(va_dir)
    assert tr_imgs, f"OI(train) 이미지 없음: {tr_dir}"
    assert va_imgs, f"OI(val) 이미지 없음: {va_dir}"

    # oversample train if requested
    with open(TRAIN_LIST, "w", encoding="utf-8") as f:
        for _ in range(max(1, FOCUS_REPEAT)):
            for p in tr_imgs:
                f.write(p+"\n")
    with open(VAL_LIST, "w", encoding="utf-8") as f:
        for p in va_imgs:
            f.write(p+"\n")

    data = {
        "path": str(ROOT),
        "train": str(TRAIN_LIST),
        "val": str(VAL_LIST),
        "nc": 80,
        "names": COCO_NAMES,
    }
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True)

# ---------- conservative finetune ----------
def _get_detect(model_ultra):
    m = model_ultra.model
    det = None
    for mod in m.modules():
        if mod.__class__.__name__.lower() == "detect":
            det = mod; break
    if det is None: raise RuntimeError("Detect head not found")
    return m, det

def _enable_params(mod):
    for p in mod.parameters(): p.requires_grad = True

def _iter_cls_convs(det):
    for cv in getattr(det, "cv2", []):
        yield getattr(cv, "conv", cv)

def _iter_reg_modules(det):
    for cv in getattr(det, "cv3", []):
        yield getattr(cv, "conv", cv)
    if hasattr(det, "dfl"): yield det.dfl

def restrict_training(model_ultra, mode="head_only", cls_idx=TARGET_CLS):
    m, det = _get_detect(model_ultra)
    # freeze all
    for p in m.parameters(): p.requires_grad = False
    # enable classification convs
    for conv in _iter_cls_convs(det): _enable_params(conv)
    if mode in ("head_only","head"):
        for mod in _iter_reg_modules(det): _enable_params(mod)
    if mode == "cls_only_mask":
        import torch
        tgt = torch.as_tensor(sorted(cls_idx))
        def w_mask(g):
            if g is None: return g
            mask = torch.zeros_like(g); mask[tgt, ...] = 1
            return g * mask
        def b_mask(g):
            if g is None: return g
            mask = torch.zeros_like(g); mask[tgt] = 1
            return g * mask
        for conv in _iter_cls_convs(det):
            if hasattr(conv, "weight"): conv.weight.register_hook(w_mask)
            if getattr(conv, "bias", None) is not None: conv.bias.register_hook(b_mask)

def run_train(model, *, run_name, device, batch, workers, epochs, resume):
    return model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=IMGSZ,
        batch=batch,
        device=device,
        workers=workers,
        amp=(device != "cpu"),
        cache=False,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
        resume=bool(resume),
        verbose=True,
        lr0=LR0,
        freeze=0,
        cos_lr=COS_LR,
    )

def train_one(model_name: str):
    fix_seed()
    _ensure_lists_and_yaml()

    run_name = f"{RUN_ID}_{model_name}"
    run_dir  = PROJECT_DIR / run_name

    logger.info(f"[START] {model_name} | epochs={EPOCHS} | data={DATA_YAML} | imgsz={IMGSZ} | FT_MODE={FT_MODE}")
    try:
        model = YOLO(model_name)
        restrict_training(model, mode=FT_MODE, cls_idx=TARGET_CLS)
        run_train(model, run_name=run_name, device=(0 if torch.cuda.is_available() else "cpu"),
                  batch=batch_for(model_name), workers=WORKERS_GPU, epochs=EPOCHS, resume=False)
    except Exception as e:
        logger.exception(f"[GPU FAIL] {e}")
        if not is_oom(e): raise
        clear_cuda()
        model = YOLO(model_name)
        restrict_training(model, mode=FT_MODE, cls_idx=TARGET_CLS)
        run_train(model, run_name=run_name, device="cpu",
                  batch=CPU_BATCH, workers=0, epochs=EPOCHS, resume=True)

    # save copies
    (WEIGHT_DIR).mkdir(parents=True, exist_ok=True)
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    if best.exists(): shutil.copy2(best, WEIGHT_DIR / f"{run_name}_best.pt")
    if last.exists(): shutil.copy2(last, WEIGHT_DIR / f"{run_name}_last.pt")
    logger.info(f"[DONE] {model_name}")
    return str(run_dir)

def main():
    logger.info(f"env: cuda={torch.cuda.is_available()} | OI_ROOT={OI_ROOT}")
    logger.info(f"lists: {TRAIN_LIST}, {VAL_LIST}")
    runs = []
    for m in MODELS:
        try:
            rp = train_one(m); runs.append((m, rp))
        except Exception as e:
            logger.exception(f"[ERROR] {m}: {e}")
    logger.info(f"완료 runs={runs}")
    print("완료:", runs)

if __name__ == "__main__":
    # 예:
    # EPOCHS=20 IMGSZ=640 BATCH_V8N=32 LR0=1e-4 COS_LR=1 FOCUS_REPEAT=2 FT_MODE=head_only python finetunning_openimage.py
    # FT_MODE=cls_only_mask LR0=5e-5 EPOCHS=10 python finetunning_openimage.py
    main()
