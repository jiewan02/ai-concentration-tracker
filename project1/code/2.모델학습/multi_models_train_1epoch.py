# multi_train.py
# === YOLO 다중 모델 학습: GPU 우선, OOM 시 같은 run을 CPU로 재개(resume=True), 최종 목표 에폭까지 지속 ===
import os, sys, time, logging, warnings, shutil, random, gc
from pathlib import Path
import numpy as np, yaml, torch
from ultralytics import YOLO

# ----- PyTorch 2.6+ 안전 로더(필요시) -----
try:
    from torch.serialization import add_safe_globals
    import ultralytics.nn.tasks as ut
    add_safe_globals([ut.DetectionModel])
except Exception:
    pass

# ---------------------- 로그 ----------------------
LOG_DIR = "/home/alpaco/jws"
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
ts = time.strftime("%Y%m%d_%H%M%S")
LOG_PATH = str(Path(LOG_DIR) / f"train_{ts}.log")

root = logging.getLogger()
for h in list(root.handlers):
    root.removeHandler(h)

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

# ---------------------- 설정 ----------------------
try:
    import psutil
except Exception:
    psutil = None

ROOT        = Path("/home/alpaco/jws")
DATA_YAML   = ROOT / "face.yaml"
PROJECT_DIR = ROOT / "runs_yolo12"
WEIGHT_DIR  = ROOT / "models_yolo12"
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
WEIGHT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS        = int(os.getenv("EPOCHS", 10))
IMGSZ         = int(os.getenv("IMGSZ", 640))
BATCH_DEFAULT = int(os.getenv("BATCH", 32))
DEVICE        = 0 if torch.cuda.is_available() else "cpu"
SEED          = 777
RUN_ID        = os.getenv("RUN_ID") or time.strftime("%Y%m%d_%H%M%S")

# MODELS = ["yolo12n", "yolov8n.pt"]  # 필요 시 확장
MODELS = ["yolo12s", "yolo12l", "yolov8s.pt", "yolov8l.pt"]

BATCH_MAP = {
    "yolo12l":    int(os.getenv("BATCH_Y12L", 8)),
    "yolov8l.pt": int(os.getenv("BATCH_V8L", 8)),
    "yolo12s":    int(os.getenv("BATCH_Y12S", 16)),
    "yolov8s.pt": int(os.getenv("BATCH_V8S", 16)),
    "yolo12n":    int(os.getenv("BATCH_Y12N", 32)),
    "yolov8n.pt": int(os.getenv("BATCH_V8N", 32)),
}
def batch_for(model_name: str) -> int:
    return BATCH_MAP.get(model_name, BATCH_DEFAULT)

WORKERS_GPU = int(os.getenv("WORKERS_GPU", 2))  # OOM/Killed 회피용으로 낮춤
WORKERS_CPU = 0
CPU_BATCH   = int(os.getenv("CPU_BATCH", 8))
MEM_EVERY_N = int(os.getenv("MEM_EVERY_N", 0))  # 0이면 메모리 로깅 콜백 비활성

# ---------------------- 유틸 ----------------------
def fix_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def resolve_model_artifact(name: str) -> str:
    for p in [ROOT/f"{name}.pt", ROOT/f"{name}.yaml", Path.cwd()/f"{name}.pt", Path.cwd()/f"{name}.yaml"]:
        if p.exists(): return str(p)
    return name

def is_oom_err(e: Exception) -> bool:
    s = str(e).lower()
    keys = ["cuda out of memory", "cublas_status_alloc_failed", "cudnn", "outofmemoryerror"]
    return any(k in s for k in keys) or isinstance(e, torch.cuda.OutOfMemoryError)

def clear_cuda():
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

def _mb(x): return round(x / (1024**2), 1)
def log_mem(tag=""):
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            alloc = torch.cuda.memory_allocated(); reserved = torch.cuda.memory_reserved()
            logger.info(f"[MEM{(':'+tag) if tag else ''}] GPU alloc={_mb(alloc)}MB reserved={_mb(reserved)}MB free={_mb(free)}MB total={_mb(total)}MB")
        if psutil:
            vm = psutil.virtual_memory()
            logger.info(f"[MEM{(':'+tag) if tag else ''}] RAM used={_mb(vm.used)}MB total={_mb(vm.total)}MB")
    except Exception:
        pass

def completed_epochs(run_dir: Path) -> int:
    csv = run_dir / "results.csv"
    if csv.exists():
        try:
            with open(csv, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            return max(0, len(lines) - 1)
        except Exception:
            return 0
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        try:
            ckpt = torch.load(last, map_location="cpu", weights_only=False)
            ep = ckpt.get("epoch", None)
            if ep is not None: return int(ep) + 1
        except Exception:
            pass
    return 0

# ---------------------- 콜백(옵션) ----------------------
def cb_train_epoch_start(trainer):
    if MEM_EVERY_N == 0: return
    log_mem(f"epoch_start e{getattr(trainer,'epoch',-1)}")

def cb_train_batch_end(trainer):
    if MEM_EVERY_N == 0: return
    bi = getattr(trainer, "batch_i", -1); ep = getattr(trainer, "epoch", -1)
    if (bi + 1) % MEM_EVERY_N == 0:
        log_mem(f"e{ep} b{bi+1}")

def cb_train_epoch_end(trainer):
    if MEM_EVERY_N == 0: return
    log_mem(f"epoch_end e{getattr(trainer,'epoch',-1)}")

def run_ultra_train(model, *, device, batch, workers, run_name, epochs, resume_flag):
    model.add_callback("on_train_epoch_start", cb_train_epoch_start)
    model.add_callback("on_train_batch_end",  cb_train_batch_end)
    model.add_callback("on_train_epoch_end",  cb_train_epoch_end)
    return model.train(
        data=str(DATA_YAML),
        epochs=epochs,           # 항상 최종 목표값
        imgsz=IMGSZ,
        batch=batch,             # 정수 → autobatch 비활성
        device=device,
        workers=workers,
        amp=(device != "cpu"),
        cache=False,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
        resume=bool(resume_flag),  # True면 같은 project/name에서 정확 재개
        verbose=True
    )

# ---------------------- 학습 본문 ----------------------
def train_one(model_name: str):
    assert DATA_YAML.exists(), f"DATA_YAML not found: {DATA_YAML}"
    fix_seed()
    art = resolve_model_artifact(model_name)

    # run 폴더 결정
    existing = sorted([p for p in PROJECT_DIR.glob(f"*_{model_name}") if p.is_dir()],
                      key=lambda p: p.stat().st_mtime, reverse=True)
    run_name = existing[0].name if existing else f"{RUN_ID}_{model_name}"
    run_dir  = PROJECT_DIR / run_name

    logger.info(f"[START] {model_name} | artifact={art} | target_epochs={EPOCHS}")
    log_mem("before_train")

    # 1) 최초 시도: GPU, resume=False, epochs=최종값
    try:
        model = YOLO(art)
        logger.info(f"[GPU START] {run_name} | epochs={EPOCHS} | batch={batch_for(model_name)}")
        run_ultra_train(
            model,
            device=DEVICE,
            batch=batch_for(model_name),
            workers=WORKERS_GPU,
            run_name=run_name,
            epochs=EPOCHS,
            resume_flag=False
        )
    except Exception as e:
        logger.exception(f"[GPU FAIL @ first start] {e}")
        if not is_oom_err(e):
            raise
        clear_cuda()
        # 2) CPU로 같은 run 재개
        logger.info(f"[FALLBACK CPU] resume=True | batch={CPU_BATCH}")
        model = YOLO(art)
        run_ultra_train(
            model,
            device="cpu",
            batch=CPU_BATCH,
            workers=WORKERS_CPU,
            run_name=run_name,
            epochs=EPOCHS,
            resume_flag=True
        )

    # 3) 남았으면 GPU로 재시도 루프(필요 시)
    while completed_epochs(run_dir) < EPOCHS and torch.cuda.is_available():
        try:
            logger.info(f"[GPU RESUME] epochs_done={completed_epochs(run_dir)}/{EPOCHS}")
            model = YOLO(art)
            run_ultra_train(
                model,
                device=DEVICE,
                batch=batch_for(model_name),
                workers=WORKERS_GPU,
                run_name=run_name,
                epochs=EPOCHS,
                resume_flag=True
            )
        except Exception as e:
            logger.exception(f"[GPU FAIL @ resume] {e}")
            if not is_oom_err(e):
                raise
            clear_cuda()
            logger.info(f"[CPU CONTINUE] resume=True | batch={CPU_BATCH}")
            model = YOLO(art)
            run_ultra_train(
                model,
                device="cpu",
                batch=CPU_BATCH,
                workers=WORKERS_CPU,
                run_name=run_name,
                epochs=EPOCHS,
                resume_flag=True
            )

    # 백업
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    if best.exists(): shutil.copy2(best, WEIGHT_DIR / f"{run_name}_best.pt")
    if last.exists(): shutil.copy2(last, WEIGHT_DIR / f"{run_name}_last.pt")

    logger.info(f"[DONE] {model_name} | epochs={completed_epochs(run_dir)}")
    return str(run_dir)

# ---------------------- 엔트리포인트 ----------------------
def main():
    logger.info(f"env: cuda={torch.cuda.is_available()} | device={DEVICE}")
    logger.info(f"data: {DATA_YAML} | epochs={EPOCHS} imgsz={IMGSZ}")
    runs = []
    for m in MODELS:
        try:
            rp = train_one(m); runs.append((m, rp))
        except Exception as e:
            logger.exception(f"[ERROR] {m}: {e}")
    logger.info(f"완료 runs={runs}")
    print("완료:", runs)

if __name__ == "__main__":
    # 터미널:  python multi_train.py
    # 예) EPOCHS=10 IMGSZ=640 BATCH=32 CPU_BATCH=8 WORKERS_GPU=2 python multi_train.py
    main()
