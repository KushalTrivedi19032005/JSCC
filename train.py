"""
Training script for the JSCC Semantic Communication Model.

Usage:
    python train.py                          # Full training (700 epochs)
    python train.py --epochs 5               # Quick run
    python train.py --channel fading         # Train with flat-fading channel
    python train.py --resume checkpoint.pth  # Resume from checkpoint

All hyper-parameters are read from config.py unless overridden via CLI.
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config as cfg
from model import JSCCModel
from dataset import get_train_loader, get_test_loader
from utils import calc_psnr, calc_ssim, LPIPSMetric


# ────────────────────────── Argument parsing ───────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train JSCC model")
    p.add_argument("--epochs",    type=int,   default=cfg.EPOCHS)
    p.add_argument("--lr",        type=float, default=cfg.LR)
    p.add_argument("--batch",     type=int,   default=cfg.BATCH_TRAIN)
    p.add_argument("--channel",   type=str,   default=cfg.CHANNEL_TYPE,
                   choices=["awgn", "fading"])
    p.add_argument("--tau",       type=int,   default=cfg.TAU)
    p.add_argument("--resume",    type=str,   default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--eval-only", action="store_true",
                   help="Run evaluation on the test set and exit")
    p.add_argument("--dry-run",   action="store_true",
                   help="Run one batch of training to verify everything works")
    return p.parse_args()


# ────────────────────────── Training ───────────────────────────────────

def train_one_epoch(
    model: JSCCModel,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    dry_run: bool = False,
):
    model.train()
    running_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch_idx, (lr_img, hr_img) in enumerate(pbar):
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)
        B = lr_img.size(0)

        # Sample SNR uniformly from [SNR_LOW, SNR_HIGH] dB per sample
        snr = (
            torch.rand(B, 1, device=device) * (cfg.SNR_HIGH - cfg.SNR_LOW)
            + cfg.SNR_LOW
        )

        # Forward
        img_hat = model(lr_img, snr)

        # L2 loss
        loss = criterion(img_hat, hr_img)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.5f}")

        if dry_run:
            break

    return running_loss / max(n_batches, 1)


# ────────────────────────── Evaluation ─────────────────────────────────

@torch.no_grad()
def evaluate(
    model: JSCCModel,
    loader,
    device: torch.device,
    lpips_metric: LPIPSMetric,
    snr_values: list = None,
):
    """
    Evaluate on the test set for multiple fixed SNR points.
    Returns a dict  {snr_db: {psnr, ssim, lpips}}.
    """
    if snr_values is None:
        snr_values = [0, 3, 6, 9, 12]

    model.eval()
    results = {}

    for snr_db in snr_values:
        total_psnr = 0.0
        total_ssim = 0.0
        total_lpips = 0.0
        n_samples = 0

        for lr_img, hr_img in loader:
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)
            B = lr_img.size(0)

            snr = torch.full((B, 1), snr_db, device=device, dtype=torch.float32)
            img_hat = model(lr_img, snr)

            # Clamp output to valid range
            img_hat = img_hat.clamp(0, 1)

            total_psnr += calc_psnr(hr_img, img_hat).item() * B
            total_ssim += calc_ssim(hr_img, img_hat).item() * B
            total_lpips += lpips_metric(hr_img, img_hat).item() * B
            n_samples += B

        results[snr_db] = {
            "psnr": total_psnr / n_samples,
            "ssim": total_ssim / n_samples,
            "lpips": total_lpips / n_samples,
        }

    return results


# ────────────────────────── Main ───────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Directories ──
    os.makedirs(cfg.CKPT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)

    # ── Model ──
    model = JSCCModel(
        channel_type=args.channel,
        tau=args.tau,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # ── Optimizer & Loss ──
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()  # L2 loss

    # ── Resume ──
    start_epoch = 1
    best_psnr = 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", 0.0)
        print(f"Resumed from epoch {start_epoch - 1}, best PSNR = {best_psnr:.2f} dB")

    # ── Data ──
    train_loader = get_train_loader(batch_size=args.batch, tau=args.tau)
    print(f"Training samples : {len(train_loader.dataset)}")
    test_loader = None
    lpips_metric = None
    if not args.dry_run or args.eval_only:
        test_loader = get_test_loader(batch_size=cfg.BATCH_VAL, tau=args.tau)
        print(f"Test samples     : {len(test_loader.dataset)}")
        # ── LPIPS metric (lazy init) ──
        lpips_metric = LPIPSMetric(device=device)

    # ── Eval-only mode ──
    if args.eval_only:
        results = evaluate(model, test_loader, device, lpips_metric)
        print("\nEvaluation Results")
        for snr_db, m in sorted(results.items()):
            print(f"  SNR={snr_db:2d} dB  |  PSNR={m['psnr']:.2f}  "
                  f"SSIM={m['ssim']:.4f}  LPIPS={m['lpips']:.4f}")
        return

    # ── TensorBoard writer ──
    writer = SummaryWriter(log_dir=cfg.LOG_DIR)

    # ── Training loop ──
    print(f"\nStarting training for {args.epochs} epochs...\n")
    for epoch in range(start_epoch, start_epoch + args.epochs):
        t0 = time.time()

        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch,
            dry_run=args.dry_run,
        )
        elapsed = time.time() - t0

        writer.add_scalar("train/loss", avg_loss, epoch)
        print(f"Epoch {epoch:03d}  |  loss = {avg_loss:.5f}  |  time = {elapsed:.1f}s")

        # ── Periodic evaluation ──
        if test_loader is not None and (epoch % cfg.EVAL_EVERY == 0 or epoch == start_epoch):
            results = evaluate(model, test_loader, device, lpips_metric)
            mid_snr = (cfg.SNR_LOW + cfg.SNR_HIGH) // 2
            mid = results.get(mid_snr, results.get(6, list(results.values())[0]))
            print(f"         |  PSNR@{mid_snr}dB = {mid['psnr']:.2f}  "
                  f"SSIM = {mid['ssim']:.4f}  LPIPS = {mid['lpips']:.4f}")

            for snr_db, m in results.items():
                writer.add_scalar(f"val/psnr_snr{snr_db}", m["psnr"], epoch)
                writer.add_scalar(f"val/ssim_snr{snr_db}", m["ssim"], epoch)
                writer.add_scalar(f"val/lpips_snr{snr_db}", m["lpips"], epoch)

            # Save best model (based on mid-SNR PSNR)
            if mid["psnr"] > best_psnr:
                best_psnr = mid["psnr"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_psnr": best_psnr,
                    },
                    os.path.join(cfg.CKPT_DIR, "best_model.pth"),
                )
                print(f"         |  New best model saved (PSNR = {best_psnr:.2f} dB)")

        # ── Periodic checkpoint ──
        if epoch % cfg.SAVE_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_psnr": best_psnr,
                },
                os.path.join(cfg.CKPT_DIR, f"epoch_{epoch:04d}.pth"),
            )

        if args.dry_run:
            print("Dry run complete - exiting.")
            break

    writer.close()
    print(f"\nTraining finished.  Best PSNR = {best_psnr:.2f} dB")
    print(f"Checkpoints saved to {cfg.CKPT_DIR}")


if __name__ == "__main__":
    main()
