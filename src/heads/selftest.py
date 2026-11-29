"""Run the synthetic test suite on a compute node (GPU visible → D also exercised on CUDA/bf16)."""
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

base = Path(os.environ.get("TMPDIR", str(GP.WORK / "runtime"))) / "pytest"
env = dict(os.environ, T2H_SYNTHETIC="1")
env.pop("CUDA_VISIBLE_DEVICES", None) if os.environ.get("T2H_CPU_TESTS") else None
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={base}",
                    *([str(CODE / a) for a in sys.argv[1:]] or [str(CODE / "tests")])], cwd=str(CODE), env=env)
gpu = subprocess.run([sys.executable, "-c", (
    "import sys; sys.path.insert(0, '.');"
    "import torch, numpy as np, time;"
    "from setmodel import SetModel, smooth_targets;"
    "from movefeat import MOVE_FEATS, GAME_FEATS;"
    "d=torch.device('cuda'); m=SetModel().to(d); opt=torch.optim.AdamW(m.parameters(), 3e-4);"
    "B=400; L=384; x=torch.randn(B,L,MOVE_FEATS,device=d); mask=torch.ones(B,L,dtype=torch.bool,device=d);"
    "tgt=torch.rand(B,L,device=d)<0.5; g=torch.randn(B,GAME_FEATS,device=d); q=torch.arange(B,device=d)//12;"
    "ng=torch.bincount(q).float(); y=torch.randint(0,10,(len(ng),),device=d);"
    "t0=time.time()\n"
    "for _ in range(20):\n"
    "    with torch.autocast('cuda', dtype=torch.bfloat16):\n"
    "        z=m(x,mask,tgt,g,q,ng)\n"
    "    loss=-(smooth_targets(y,0.1)*torch.log_softmax(z.float(),1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()\n"
    "torch.cuda.synchronize(); print('gpu step ms', round((time.time()-t0)/20*1000,1), 'loss', float(loss), 'mem GB', round(torch.cuda.max_memory_allocated()/1e9,2))"
)], cwd=str(CODE), env=dict(os.environ))
sys.exit(r.returncode or gpu.returncode)
