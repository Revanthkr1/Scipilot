"""Train one model on one GPU; run two copies (cuda:0, cuda:1) for a head-to-head.

Every setting except --model is shared, so the comparison differs only in the
architecture implementation. Re-running the same command resumes from last.pt.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from scipilot.core.paths import artifacts_dir  # noqa: E402

from scipilot.physics_ai.bumperbeam_setup import build_frames  # noqa: E402
from scipilot.physics_ai.train import TrainConfig, fit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["scipilot_mgn", "physicsnemo_mgn"])
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--max-minutes", type=float, default=600.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--loss", default="standardised", choices=["standardised", "mm"])
ap.add_argument("--run-name", default=None)
args = ap.parse_args()

device = torch.device(args.device)
if device.type == "cuda":
    torch.cuda.set_device(device)
data, node_mask, split = build_frames()
cfg = TrainConfig(model=args.model, hidden=128, steps=15, layers=2, epochs=args.epochs, batch_size=2,
                  lr=1e-4, lr_min=1e-6, eval_every=5, loss=args.loss, seed=args.seed, max_minutes=args.max_minutes,
                  notes={"split": split["fingerprint"], "data": "bumperbeam_disp_v1",
                         "graph": "graph_bumperbeam_v1", "strategy": "time-conditioned (B)"})
out = artifacts_dir() / "runs" / (args.run_name or f"{args.model}{'' if args.loss == 'standardised' else '_' + args.loss}_s{args.seed}")
print(fit(cfg, data, split["members"]["train"], split["members"]["val"], out, node_mask, device,
          log=lambda s: print(s, flush=True)), flush=True)